# tokenizer

Fast, pure-Vertex tokenizer engine for [Vertex](https://github.com/vertex-language/vertex), supporting **BPE** (byte-level and SentencePiece-style), **Unigram**, **WordPiece**, and **WordLevel** models loaded from **Hugging Face `tokenizer.json`**, **GGUF embedded metadata (`tokenizer.ggml.*`)**, and **Tiktoken (`*.tiktoken`)** files.

## Installation

Install [Vertex](https://github.com/vertex-language/vertex) if you haven't yet:

```bash
# Linux and macOS
curl -fsSL https://vertex-language.github.io/install.sh | sh
```

```powershell
# Windows (PowerShell)
irm https://vertex-language.github.io/install.ps1 | iex
```

Then add `tokenizer` to your module:

```bash
vertex add tokenizer
```

## Usage

```vertex
import "tokenizer"
import { Tokenizer } from "tokenizer"

func main() -> tokenizer.Result<()> {
    // Load tokenizer.json (+ optional tokenizer_config.json) from a model directory
    let tok = Tokenizer.fromDirBlocking("./models/qwen3-8b")?

    let enc = tok.encode("Hello, world! 🚀")?
    println("ids:    {:?}", enc.ids())
    println("tokens: {:?}", enc.tokens())

    let text = tok.decode(enc.ids(), true)?
    assertEq(text.asStr(), "Hello, world! 🚀")
    Ok(())
}
```

Or add `tokenizer` manually in `vs.mod`:

```pkl
deps {
    tokenizer = "*"
}
```

### Loading from GGUF Metadata (Header-Only)

Load a model's embedded tokenizer straight from a `.gguf` file without reading or mapping weight tensors:

```vertex
import "tokenizer"
import { Tokenizer } from "tokenizer"

func inspectGgufTokenizer(path: &string) -> tokenizer.Result<()> {
    let tok = Tokenizer.fromGgufFileBlocking(path)?
    println("vocab={}, bos={:?}, eos={:?}", tok.vocabSize(), tok.bosId(), tok.eosId())

    if let Some(tpl) = tok.chatTemplate() {
        println("chat template: {} bytes", tpl.len())
    }

    let ids = tok.encodeIds("Explain quantum tunneling briefly.")?
    println("token count: {}", ids.len())
    Ok(())
}
```

### Streaming UTF-8 Detokenization

Buffer incomplete multi-byte UTF-8 sequences (such as 4-byte emojis or CJK characters split across tokens) cleanly during token-by-token generation:

```vertex
import "tokenizer"
import { Tokenizer } from "tokenizer"

func streamDecode(tok: &Tokenizer, generatedIds: &[uint32]) -> tokenizer.Result<()> {
    var stream = tok.decodeStream(true) // skipSpecialTokens = true
    for id in generatedIds {
        if let Some(chunk) = stream.step(*id)? {
            print("{chunk}")
        }
    }
    let tail = stream.flush()
    if !tail.isEmpty() {
        print("{tail}")
    }
    println("")
    Ok(())
}
```

### Tiktoken and Untrusted Input Safety

Load `.tiktoken` rank files with built-in presets (`O200kBase`, `Cl100kBase`, `Llama3`, `R50kBase`, `P50kBase`), or disable special-token parsing when encoding raw user input:

```vertex
import "tokenizer"
import { Tokenizer, EncodeOptions, TiktokenPreset } from "tokenizer"

func tiktokenAndOptions() -> tokenizer.Result<()> {
    let o200k = Tokenizer.fromTiktokenFileBlocking("./o200k_base.tiktoken", TiktokenPreset.O200kBase)?

    let safeOpts = EncodeOptions.new()
        .withAddSpecialTokens(false)
        .withParseSpecialTokens(false)
        .withReturnOffsets(true)
    let enc = o200k.encodeWith("<|endoftext|> literal text", &safeOpts)?
    println("tokens: {}, offsets: {}", enc.len(), enc.offsets().len())
    Ok(())
}
```

## Examples

```bash
vertex run ./examples/tokenize -- path/to/tokenizer.json "Hello, world!"
vertex run ./examples/tokenize -- path/to/model.gguf "Hello, world!"
```

## Testing

```bash
vertex test
```

## License

MIT — see [LICENSE](LICENSE).
