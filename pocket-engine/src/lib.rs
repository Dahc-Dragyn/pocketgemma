mod quantized_gemma;

use anyhow::Context;
use candle_core::{Device, Tensor};
use candle_transformers::generation::LogitsProcessor;
use quantized_gemma::ModelWeights;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

#[derive(Clone)]
pub struct LocalEngine {
    model: Arc<Mutex<ModelWeights>>,
    tokenizer: Arc<Tokenizer>,
}

impl LocalEngine {
    /// Loads GGUF weights onto the CPU and parses the tokenizer from the given paths
    pub fn load(model_path: &Path, tokenizer_path: &Path) -> anyhow::Result<Self> {
        let mut file = File::open(model_path)
            .with_context(|| format!("Failed to open GGUF model file: {:?}", model_path))?;

        // Ingest the GGUF file contents
        let content = candle_core::quantized::gguf_file::Content::read(&mut file)
            .context("Failed to parse GGUF file metadata")?;

        // Instantiate ModelWeights on CPU (dynamically detects Gemma 2 from GGUF headers)
        let model_weights = ModelWeights::from_gguf(content, &mut file, &Device::Cpu)
            .context("Failed to load quantized Gemma 2 weights from GGUF content")?;

        // Load the tokenizer
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Tokenizer error: {}", e))
            .with_context(|| format!("Failed to load tokenizer JSON file: {:?}", tokenizer_path))?;

        Ok(Self {
            model: Arc::new(Mutex::new(model_weights)),
            tokenizer: Arc::new(tokenizer),
        })
    }

    /// Asynchronously streams generated tokens across a tokio mpsc channel
    pub async fn generate_stream(
        &self,
        prompt: &str,
        tx: tokio::sync::mpsc::Sender<String>,
    ) -> anyhow::Result<()> {
        let model_arc = Arc::clone(&self.model);
        let tokenizer_arc = Arc::clone(&self.tokenizer);
        let prompt_str = prompt.to_string();

        // Offload the heavy blocking tensor computations to spawn_blocking
        tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
            let mut model_lock = model_arc
                .lock()
                .map_err(|e| anyhow::anyhow!("Model mutex poisoned: {}", e))?;

            // Setup LogitsProcessor with a default seed and conservative parameters (temperature = 0.3, top_p = 0.85)
            let mut logits_processor = LogitsProcessor::new(299792458, Some(0.3), Some(0.85));

            // Tokenize input prompt
            let tokens = tokenizer_arc
                .encode(prompt_str.as_str(), true)
                .map_err(|e| anyhow::anyhow!("Tokenization failed: {}", e))?;
            let input_ids = tokens.get_ids();

            if input_ids.is_empty() {
                anyhow::bail!("Input prompt generated zero tokens");
            }

            // Detect EOS token IDs in tokenizer vocabulary for Gemma 2
            let eos_token_id = tokenizer_arc
                .token_to_id("<end_of_turn>")
                .or_else(|| tokenizer_arc.token_to_id("<eos>"))
                .or_else(|| tokenizer_arc.token_to_id("</s>"))
                .unwrap_or(1); // Gemma's standard EOS token ID is 1 (<eos>)

            let mut tokens_list = input_ids.to_vec();
            let mut pos = 0;
            let mut consecutive_whitespace = 0;
            let max_tokens = 512;

            for i in 0..max_tokens {
                let input = if i == 0 {
                    // Prefill phase: feed the entire prompt
                    Tensor::new(tokens_list.as_slice(), &Device::Cpu)
                        .context("Failed to construct prefill tensor")?
                        .unsqueeze(0)
                        .context("Failed to unsqueeze prefill tensor")?
                } else {
                    // Autoregressive phase: feed only the single last generated token
                    let last_token = *tokens_list
                        .last()
                        .ok_or_else(|| anyhow::anyhow!("Token sequence is empty"))?;
                    Tensor::new(&[last_token], &Device::Cpu)
                        .context("Failed to construct autoregressive tensor")?
                        .unsqueeze(0)
                        .context("Failed to unsqueeze autoregressive tensor")?
                };

                // Compute logits using forward pass on CPU GGUF model
                let logits = model_lock
                    .forward(&input, pos)
                    .context("Model forward pass failed")?;

                // Advance prompt sequence context index
                pos += input.dim(1).context("Failed to read sequence dimension")?;

                // Squeeze to extract logits for the last token.
                // In quantized_gemma, forward already slices internally so the shape is (1, vocab_size)
                let last_logits = logits.squeeze(0).context("Failed to squeeze logits")?;

                // Retrieve raw logits as a CPU-accessible 1D vector to apply penalty
                let mut logits_vec = last_logits.to_vec1::<f32>().context("Failed to read logits into 1D vec")?;

                // Apply repetition penalty over the last 512 tokens (repeat_last_n = 512, repeat_penalty = 1.25)
                let start_idx = tokens_list.len().saturating_sub(512);
                for &prev_token in &tokens_list[start_idx..] {
                    // Strict stop token bypass: do not penalize standard/native EOS & EOT signals
                    if prev_token == 1 || prev_token == 2 || prev_token == 107 {
                        continue;
                    }
                    let prev_token_usize = prev_token as usize;
                    if prev_token_usize < logits_vec.len() {
                        let logit = logits_vec[prev_token_usize];
                        if logit >= 0.0 {
                            logits_vec[prev_token_usize] = logit / 1.25;
                        } else {
                            logits_vec[prev_token_usize] = logit * 1.25;
                        }
                    }
                }

                // Construct a new penalized logits tensor
                let penalized_logits = Tensor::new(logits_vec.as_slice(), &Device::Cpu)
                    .context("Failed to construct penalized logits tensor")?;

                // Sample next token ID
                let next_token = logits_processor
                    .sample(&penalized_logits)
                    .context("Logits sampling failed")?;

                // Check for end of sequence signal
                if next_token == eos_token_id || next_token == 1 || next_token == 2 || next_token == 107 {
                    break;
                }

                // Append token ID to context list
                tokens_list.push(next_token);

                // Decode token ID to String slice
                if let Ok(token_str) = tokenizer_arc.decode(&[next_token], true) {
                    // Text-fallback safety check for stop tokens
                    if token_str.contains("<end_of_turn>") || token_str.contains("<eos>") {
                        break;
                    }

                    // Trim & Flush safety check to prevent endless whitespace loops
                    if token_str.trim().is_empty() {
                        consecutive_whitespace += 1;
                        if consecutive_whitespace >= 10 { // safety threshold of 10 consecutive empty/whitespace pieces
                            break;
                        }
                    } else {
                        consecutive_whitespace = 0;
                    }

                    print!("{}", token_str);
                    std::io::stdout().flush().unwrap();
                    // Check if channel is still open before sending
                    if tx.blocking_send(token_str).is_err() {
                        // Receiver dropped, stop generation gracefully
                        break;
                    }
                }
            }

            drop(tx);
            Ok(())
        })
        .await
        .context("Tokio spawn_blocking task join failed")?
    }
}
