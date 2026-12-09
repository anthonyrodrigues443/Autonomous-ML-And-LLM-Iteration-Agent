# GPT-4.1

> For the complete documentation index, see [llms.txt](/llms.txt). Markdown versions of documentation pages are available by appending `.md` to the page URL.

> Smartest non-reasoning model

Model ID: `gpt-4.1`

Status: Deprecated

GPT-4.1 excels at instruction following and tool calling, with broad 
knowledge across domains. It features a 1M token context window, and
low latency without a reasoning step.

Note that we recommend starting with [GPT-5](/api/docs/models/gpt-5) for complex tasks.

## Model details

- Default snapshot: `gpt-4.1-2025-04-14`
- Input modalities: text, image
- Output modalities: text
- 1,047,576 context window
- 32,768 max output tokens
- Jun 01, 2024 knowledge cutoff

## Endpoints

| Endpoint | Route | Support |
| --- | --- | --- |
| Live | `v1/live/sessions` | Not supported |
| Chat Completions | `v1/chat/completions` | Supported |
| Responses | `v1/responses` | Supported |
| Realtime | `v1/realtime` | Not supported |
| Realtime translation | `v1/realtime/translations` | Not supported |
| Realtime transcription | `v1/realtime/transcription_sessions` | Not supported |
| Assistants | `v1/assistants` | Supported |
| Batch | `v1/batch` | Supported |
| Fine-tuning | `v1/fine-tuning` | Supported |
| Embeddings | `v1/embeddings` | Not supported |
| Image generation | `v1/images/generations` | Not supported |
| Videos | `v1/videos` | Not supported |
| Image edit | `v1/images/edits` | Not supported |
| Speech generation | `v1/audio/speech` | Not supported |
| Transcription | `v1/audio/transcriptions` | Not supported |
| Translation | `v1/audio/translations` | Not supported |
| Moderation | `v1/moderations` | Not supported |
| Completions (legacy) | `v1/completions` | Not supported |

## Supported features

- streaming
- structured_outputs
- predicted_outputs
- function_calling
- file_search
- file_uploads
- image_input
- web_search
- fine_tuning
- prompt_caching
