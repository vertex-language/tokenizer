/// CLI tool to inspect and run a tokenizer from `tokenizer.json`, `.gguf`, or `.tiktoken`.
///
/// Run:
///   vertex run ./examples/tokenize -- <path> <text>
package main

import "env"
import "tokenizer"
import { Tokenizer, TiktokenPreset } from "tokenizer"

func loadAny(path: &string) -> tokenizer.Result<Tokenizer> {
    if path.endsWith(".gguf") {
        return Tokenizer.fromGgufFileBlocking(path)
    }
    if path.endsWith(".tiktoken") {
        return Tokenizer.fromTiktokenFileBlocking(path, TiktokenPreset.O200kBase)
    }
    if path.endsWith(".json") {
        return Tokenizer.fromFileBlocking(path)
    }
    Tokenizer.fromDirBlocking(path)
}

func run(path: &string, text: &string) -> tokenizer.Result<()> {
    let tok = loadAny(path)?
    println("vocab={} bos={:?} eos={:?} pad={:?} unk={:?}", tok.vocabSize(), tok.bosId(), tok.eosId(), tok.padId(), tok.unkId())
    if let Some(tpl) = tok.chatTemplate() {
        println("chat_template: {} bytes", tpl.len())
    }
    let enc = tok.encode(text)?
    println("ids ({}): {:?}", enc.len(), enc.ids())
    println("tokens:  {:?}", enc.tokens())
    let decoded = tok.decode(enc.ids(), true)?
    println("decoded: {decoded}")
    Ok(())
}

func main() {
    let args = env.args()
    if args.len() < 3 {
        eprintln("usage: vertex run ./examples/tokenize -- <tokenizer.json|dir|model.gguf|file.tiktoken> <text>")
        return
    }
    match run(args[1].asStr(), args[2].asStr()) {
        Ok(()) => {}
        Err(e) => eprintln("error: {e}")
    }
}
