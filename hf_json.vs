/// Hugging Face `tokenizer.json` and `tokenizer_config.json` loader.
package tokenizer

import { HashMap } from "collections"
import "json"
import { Value } from "json"

internal func loadFromHfJson(jsonStr: &string, configJson: Option<&string>) -> Result<Tokenizer> {
    let root: Value = match json.fromStr(jsonStr) {
        Ok(v) => v
        Err(e) => return Err(Error.fromJson(e))
    }
    let Some(obj) = root.asObject() else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("tokenizer.json root must be a JSON object")))
    }

    // 1. Parse model & vocabulary
    let Some(modelVal) = obj.get("model") else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("tokenizer.json missing `model` field")))
    }
    var vocab: HashMap<string, uint32> = HashMap.new()
    var idToToken: Vec<Option<string>> = Vec.new()
    var specialTokens = SpecialTokens.empty()

    let model = parseHfModel(modelVal, &mut vocab, &mut idToToken, &mut specialTokens)?

    // 2. Parse added_tokens (and ensure they exist in vocab / idToToken)
    var addedTokens: Vec<AddedToken> = Vec.new()
    if let Some(addedVal) = obj.get("added_tokens") {
        if let Some(arr) = addedVal.asArray() {
            var i: uint = 0
            while i < arr.len() {
                if let Some(tok) = parseAddedToken(&arr[i])? {
                    let id = tok.id
                    if (id as uint) >= DEFAULT_MAX_VOCAB_SIZE {
                        return Err(Error.new(
                            ErrorKind.LimitExceeded,
                            format("added token id {id} exceeds max vocab size"),
                        ))
                    }
                    ensureIdCapacity(&mut idToToken, id as uint + 1)
                    if idToToken[id as uint].isNone() {
                        idToToken[id as uint] = Some(tok.content.clone())
                    }
                    if !vocab.containsKey(tok.content.asStr()) {
                        vocab.insert(tok.content.clone(), id)
                    }
                    addedTokens.push(tok)
                }
                i += 1
            }
        }
    }

    // 3. Parse pipeline stages
    let normalizer = match obj.get("normalizer") {
        Some(v) if !v.isNull() => parseHfNormalizer(v)?
        _ => Normalizer.None
    }
    let preTokenizer = match obj.get("pre_tokenizer") {
        Some(v) if !v.isNull() => parseHfPreTokenizer(v)?
        _ => PreTokenizer.None
    }
    var postProcessor = match obj.get("post_processor") {
        Some(v) if !v.isNull() => parseHfPostProcessor(v, &vocab)?
        _ => PostProcessor.None
    }
    let decoder = match obj.get("decoder") {
        Some(v) if !v.isNull() => parseHfDecoder(v)?
        _ => Decoder.None
    }

    // Infer common special token IDs from added_tokens / vocab if not already set
    inferSpecialsFromVocab(&vocab, &mut specialTokens)

    // 4. Optional tokenizer_config.json overrides (chat_template, bos/eos/pad/unk, add_bos/eos)
    var chatTemplate: Option<string> = None
    if let Some(cfgStr) = configJson {
        applyHfTokenizerConfig(cfgStr, &vocab, &mut specialTokens, &mut postProcessor, &mut chatTemplate)?
    }

    Ok(Tokenizer.newInternal(
        model,
        vocab,
        idToToken,
        Vec.new(),
        addedTokens,
        normalizer,
        preTokenizer,
        postProcessor,
        decoder,
        specialTokens,
        chatTemplate,
    ))
}

func ensureIdCapacity(idToToken: &mut Vec<Option<string>>, needed: uint) {
    while idToToken.len() < needed {
        idToToken.push(None)
    }
}

func parseAddedToken(val: &Value) -> Result<Option<AddedToken>> {
    let Some(obj) = val.asObject() else { return Ok(None) }
    let Some(idU64) = obj.get("id").andThen(func(v) { v.asU64() }) else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("added_tokens entry missing integer `id`")))
    }
    let Some(content) = obj.get("content").andThen(func(v) { v.asStr() }) else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("added_tokens entry missing string `content`")))
    }
    Ok(Some(AddedToken {
        id: idU64 as uint32,
        content: String.from(content),
        singleWord: obj.get("single_word").andThen(func(v) { v.asBool() }).unwrapOr(false),
        lstrip: obj.get("lstrip").andThen(func(v) { v.asBool() }).unwrapOr(false),
        rstrip: obj.get("rstrip").andThen(func(v) { v.asBool() }).unwrapOr(false),
        normalized: obj.get("normalized").andThen(func(v) { v.asBool() }).unwrapOr(false),
        special: obj.get("special").andThen(func(v) { v.asBool() }).unwrapOr(false),
    }))
}

func parseHfModel(
    val: &Value,
    vocab: &mut HashMap<string, uint32>,
    idToToken: &mut Vec<Option<string>>,
    specialTokens: &mut SpecialTokens,
) -> Result<TokenModel> {
    let Some(obj) = val.asObject() else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("`model` must be a JSON object")))
    }
    let modelType = match obj.get("type").andThen(func(v) { v.asStr() }) {
        Some(t) => t
        None => {
            // Infer from fields if `type` omitted in older files
            if obj.containsKey("merges") { "BPE" }
            else if obj.containsKey("continuing_subword_prefix") { "WordPiece" }
            else if obj.get("vocab").andThen(func(v) { v.asArray() }).isSome() { "Unigram" }
            else { "WordLevel" }
        }
    }

    match modelType {
        "BPE" => {
            parseVocabObject(obj.get("vocab"), vocab, idToToken)?
            let unkToken = obj.get("unk_token").andThen(func(v) { v.asStr() })
            let unkId = unkToken.andThen(func(t) { vocab.get(t).copied() })
            specialTokens.unkId = unkId
            let contPrefix = obj.get("continuing_subword_prefix").andThen(func(v) { v.asStr() }).map(func(s) { String.from(s) })
            let endSuffix = obj.get("end_of_word_suffix").andThen(func(v) { v.asStr() }).map(func(s) { String.from(s) })
            let fuseUnk = obj.get("fuse_unk").andThen(func(v) { v.asBool() }).unwrapOr(false)
            let byteFallback = obj.get("byte_fallback").andThen(func(v) { v.asBool() }).unwrapOr(false)
            let ignoreMerges = obj.get("ignore_merges").andThen(func(v) { v.asBool() }).unwrapOr(false)

            var merges: HashMap<uint64, (uint32, uint32)> = HashMap.new()
            if let Some(mVal) = obj.get("merges") {
                if let Some(mArr) = mVal.asArray() {
                    var rank: uint32 = 0
                    var i: uint = 0
                    while i < mArr.len() {
                        if let Some((a, b)) = parseMergeEntry(&mArr[i])? {
                            if let (Some(lid), Some(rid)) = (vocab.get(a.asStr()), vocab.get(b.asStr())) {
                                // Construct merged piece string (stripping continuingSubwordPrefix from b if present)
                                let mergedStr = joinMergePieces(a.asStr(), b.asStr(), &contPrefix)
                                if let Some(mid) = vocab.get(mergedStr.asStr()) {
                                    let k = pairKey(*lid, *rid)
                                    if !merges.containsKey(&k) {
                                        merges.insert(k, (rank, *mid))
                                    }
                                }
                            }
                            rank += 1
                        }
                        i += 1
                    }
                }
            }

            Ok(TokenModel.Bpe(BpeModel.newRank(
                vocab.clone(),
                idToToken.clone(),
                merges,
                unkId,
                contPrefix,
                endSuffix,
                fuseUnk,
                byteFallback,
                ignoreMerges,
            )))
        }
        "Unigram" => {
            let Some(arr) = obj.get("vocab").andThen(func(v) { v.asArray() }) else {
                return Err(Error.new(ErrorKind.InvalidFormat, String.from("Unigram `model.vocab` must be an array of [token, score] pairs")))
            }
            if arr.len() > DEFAULT_MAX_VOCAB_SIZE {
                return Err(Error.new(ErrorKind.LimitExceeded, String.from("Unigram vocab exceeds max size")))
            }
            var pieces: Vec<(string, float64)> = Vec.withCapacity(arr.len())
            ensureIdCapacity(idToToken, arr.len())
            var i: uint = 0
            while i < arr.len() {
                let Some(pair) = arr[i].asArray() else {
                    return Err(Error.new(ErrorKind.InvalidFormat, String.from("Unigram vocab entry must be a 2-element array")))
                }
                if pair.len() < 2 {
                    return Err(Error.new(ErrorKind.InvalidFormat, String.from("Unigram vocab entry must have [token, score]")))
                }
                let Some(tok) = pair[0].asStr() else {
                    return Err(Error.new(ErrorKind.InvalidFormat, String.from("Unigram vocab token must be a string")))
                }
                let score = pair[1].asF64().unwrapOr(0.0)
                let tokOwned = String.from(tok)
                if !vocab.containsKey(tok) {
                    vocab.insert(tokOwned.clone(), i as uint32)
                }
                idToToken[i] = Some(tokOwned.clone())
                pieces.push((tokOwned, score))
                i += 1
            }
            let unkId = obj.get("unk_id").andThen(func(v) { v.asU64() }).unwrapOr(0) as uint32
            specialTokens.unkId = Some(unkId)
            let byteFallback = obj.get("byte_fallback").andThen(func(v) { v.asBool() }).unwrapOr(false)
            Ok(TokenModel.Unigram(UnigramModel.build(pieces.asSlice(), unkId, vocab, byteFallback)))
        }
        "WordPiece" => {
            parseVocabObject(obj.get("vocab"), vocab, idToToken)?
            let unkToken = obj.get("unk_token").andThen(func(v) { v.asStr() }).unwrapOr("[UNK]")
            let unkId = vocab.get(unkToken).copied().unwrapOr(0)
            specialTokens.unkId = Some(unkId)
            let prefix = obj.get("continuing_subword_prefix").andThen(func(v) { v.asStr() }).unwrapOr("##")
            let maxChars = obj.get("max_input_chars_per_word").andThen(func(v) { v.asU64() }).unwrapOr(100) as uint
            Ok(TokenModel.WordPiece(WordPieceModel.new(
                vocab.clone(),
                unkId,
                String.from(prefix),
                maxChars,
            )))
        }
        "WordLevel" => {
            parseVocabObject(obj.get("vocab"), vocab, idToToken)?
            let unkId = obj.get("unk_token").andThen(func(v) { v.asStr() }).andThen(func(t) { vocab.get(t).copied() })
            specialTokens.unkId = unkId
            Ok(TokenModel.WordLevel(WordLevelModel.new(vocab.clone(), unkId)))
        }
        other => Err(Error.new(ErrorKind.UnsupportedModel, format("unsupported HF model type `{other}`")))
    }
}

func parseVocabObject(
    valOpt: Option<&Value>,
    vocab: &mut HashMap<string, uint32>,
    idToToken: &mut Vec<Option<string>>,
) -> Result<()> {
    let Some(val) = valOpt else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("model missing `vocab` object")))
    }
    let Some(map) = val.asObject() else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("model `vocab` must be a JSON object")))
    }
    if map.len() > DEFAULT_MAX_VOCAB_SIZE {
        return Err(Error.new(ErrorKind.LimitExceeded, String.from("vocab exceeds maximum allowed size")))
    }
    var maxId: uint = 0
    for (_, v) in map.iter() {
        let Some(id) = v.asU64() else {
            return Err(Error.new(ErrorKind.InvalidFormat, String.from("vocab token ID must be a non-negative integer")))
        }
        if (id as uint) >= DEFAULT_MAX_VOCAB_SIZE {
            return Err(Error.new(ErrorKind.LimitExceeded, format("vocab id {id} exceeds max limit")))
        }
        if (id as uint) + 1 > maxId {
            maxId = (id as uint) + 1
        }
    }
    ensureIdCapacity(idToToken, maxId)
    for (k, v) in map.iter() {
        let id = v.asU64().unwrap() as uint32
        vocab.insert(k.clone(), id)
        idToToken[id as uint] = Some(k.clone())
    }
    Ok(())
}

/// Parses either legacy `"a b"` string merge or newer `["a", "b"]` tuple merge.
func parseMergeEntry(val: &Value) -> Result<Option<(string, string)>> {
    if let Some(s) = val.asStr() {
        // Find the first ASCII space separator
        let b = s.asBytes()
        var i: uint = 0
        while i < b.len() {
            if b[i] == b' ' {
                return Ok(Some((String.from(&s[0..i]), String.from(&s[i + 1..b.len()]))))
            }
            i += 1
        }
        return Ok(None)
    }
    if let Some(arr) = val.asArray() {
        if arr.len() == 2 {
            if let (Some(a), Some(b)) = (arr[0].asStr(), arr[1].asStr()) {
                return Ok(Some((String.from(a), String.from(b))))
            }
        }
    }
    Err(Error.new(ErrorKind.InvalidFormat, String.from("invalid BPE merge entry (expected \"a b\" or [\"a\", \"b\"])")))
}

func joinMergePieces(a: &string, b: &string, contPrefix: &Option<string>) -> string {
    let bTail = match contPrefix {
        Some(p) if !p.isEmpty() && b.startsWith(p.asStr()) => &b[p.len()..b.len()]
        _ => b
    }
    var out = String.withCapacity(a.len() + bTail.len())
    out.pushStr(a)
    out.pushStr(bTail)
    out
}

func parseHfNormalizer(val: &Value) -> Result<Normalizer> {
    let Some(obj) = val.asObject() else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("normalizer must be a JSON object")))
    }
    let Some(ty) = obj.get("type").andThen(func(v) { v.asStr() }) else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("normalizer missing `type`")))
    }
    match ty {
        "Sequence" => {
            var steps: Vec<Normalizer> = Vec.new()
            if let Some(arr) = obj.get("normalizers").andThen(func(v) { v.asArray() }) {
                var i: uint = 0
                while i < arr.len() {
                    if !arr[i].isNull() {
                        steps.push(parseHfNormalizer(&arr[i])?)
                    }
                    i += 1
                }
            }
            Ok(Normalizer.Sequence(steps))
        }
        "Prepend" => {
            let p = obj.get("prepend").andThen(func(v) { v.asStr() }).unwrapOr("")
            Ok(Normalizer.Prepend { prepend: String.from(p) })
        }
        "Replace" => {
            let content = String.from(obj.get("content").andThen(func(v) { v.asStr() }).unwrapOr(""))
            if let Some(pat) = obj.get("pattern").andThen(func(v) { v.asObject() }) {
                if let Some(s) = pat.get("String").andThen(func(v) { v.asStr() }) {
                    return Ok(Normalizer.ReplaceLiteral { pattern: String.from(s), content })
                }
                if let Some(r) = pat.get("Regex").andThen(func(v) { v.asStr() }) {
                    let re = compilePreRegex(r)?
                    return Ok(Normalizer.ReplaceRegex { regex: re, content })
                }
            }
            Ok(Normalizer.None)
        }
        "Strip" => {
            let left = obj.get("strip_left").andThen(func(v) { v.asBool() }).unwrapOr(true)
            let right = obj.get("strip_right").andThen(func(v) { v.asBool() }).unwrapOr(true)
            Ok(Normalizer.Strip { left, right })
        }
        "Lowercase" => Ok(Normalizer.Lowercase)
        "StripAccents" => Ok(Normalizer.StripAccents)
        "NFC" => Ok(Normalizer.Nfc)
        "NFKC" => Ok(Normalizer.Nfkc)
        "NFD" => Ok(Normalizer.Nfd)
        "NFKD" => Ok(Normalizer.Nfkd)
        "Nmt" => Ok(Normalizer.Nmt)
        "BertNormalizer" => {
            let cleanText = obj.get("clean_text").andThen(func(v) { v.asBool() }).unwrapOr(true)
            let handleChineseChars = obj.get("handle_chinese_chars").andThen(func(v) { v.asBool() }).unwrapOr(true)
            let lowercase = obj.get("lowercase").andThen(func(v) { v.asBool() }).unwrapOr(true)
            let doStripAccents = match obj.get("strip_accents").andThen(func(v) { v.asBool() }) {
                Some(b) => b
                None => lowercase
            }
            Ok(Normalizer.Bert { cleanText, handleChineseChars, stripAccents: doStripAccents, lowercase })
        }
        "ByteLevel" => Ok(Normalizer.ByteLevel)
        other => Err(Error.new(ErrorKind.UnsupportedNormalizer, format("unsupported HF normalizer `{other}`")))
    }
}

func parseSplitBehavior(s: &string) -> SplitBehavior {
    match s {
        "Removed" => SplitBehavior.Removed
        "Isolated" => SplitBehavior.Isolated
        "MergedWithPrevious" => SplitBehavior.MergedWithPrevious
        "MergedWithNext" => SplitBehavior.MergedWithNext
        "Contiguous" => SplitBehavior.Contiguous
        _ => SplitBehavior.Isolated
    }
}

func parsePrependScheme(obj: &json.Map<string, Value>) -> PrependScheme {
    if let Some(s) = obj.get("prepend_scheme").andThen(func(v) { v.asStr() }) {
        return match s {
            "always" => PrependScheme.Always
            "first" => PrependScheme.First
            "never" => PrependScheme.Never
            _ => PrependScheme.Always
        }
    }
    if let Some(addPrefix) = obj.get("add_prefix_space").andThen(func(v) { v.asBool() }) {
        return if addPrefix { PrependScheme.Always } else { PrependScheme.Never }
    }
    PrependScheme.Always
}

func parseHfPreTokenizer(val: &Value) -> Result<PreTokenizer> {
    let Some(obj) = val.asObject() else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("pre_tokenizer must be a JSON object")))
    }
    let Some(ty) = obj.get("type").andThen(func(v) { v.asStr() }) else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("pre_tokenizer missing `type`")))
    }
    match ty {
        "Sequence" => {
            var steps: Vec<PreTokenizer> = Vec.new()
            if let Some(arr) = obj.get("pretokenizers").andThen(func(v) { v.asArray() }) {
                var i: uint = 0
                while i < arr.len() {
                    if !arr[i].isNull() {
                        steps.push(parseHfPreTokenizer(&arr[i])?)
                    }
                    i += 1
                }
            }
            Ok(PreTokenizer.Sequence(steps))
        }
        "Split" => {
            let behavior = parseSplitBehavior(obj.get("behavior").andThen(func(v) { v.asStr() }).unwrapOr("Isolated"))
            let invert = obj.get("invert").andThen(func(v) { v.asBool() }).unwrapOr(false)
            if let Some(pat) = obj.get("pattern").andThen(func(v) { v.asObject() }) {
                if let Some(r) = pat.get("Regex").andThen(func(v) { v.asStr() }) {
                    let re = compilePreRegex(r)?
                    return Ok(PreTokenizer.SplitRegex { regex: re, behavior, invert })
                }
                if let Some(s) = pat.get("String").andThen(func(v) { v.asStr() }) {
                    return Ok(PreTokenizer.SplitLiteral { pattern: String.from(s), behavior, invert })
                }
            }
            if let Some(s) = obj.get("pattern").andThen(func(v) { v.asStr() }) {
                return Ok(PreTokenizer.SplitLiteral { pattern: String.from(s), behavior, invert })
            }
            Err(Error.new(ErrorKind.InvalidFormat, String.from("Split pre_tokenizer missing `pattern`")))
        }
        "ByteLevel" => {
            let addPrefixSpace = obj.get("add_prefix_space").andThen(func(v) { v.asBool() }).unwrapOr(true)
            let trimOffsets = obj.get("trim_offsets").andThen(func(v) { v.asBool() }).unwrapOr(true)
            let useRegex = obj.get("use_regex").andThen(func(v) { v.asBool() }).unwrapOr(true)
            let regex = if useRegex { Some(compilePreRegex(GPT2_REGEX)?) } else { None }
            Ok(PreTokenizer.ByteLevel { addPrefixSpace, trimOffsets, useRegex, regex })
        }
        "Metaspace" => {
            let repStr = obj.get("replacement").andThen(func(v) { v.asStr() }).unwrapOr("▁")
            let replacement = firstChar(repStr).unwrapOr('▁')
            let prependScheme = parsePrependScheme(obj)
            let split = obj.get("split").andThen(func(v) { v.asBool() }).unwrapOr(true)
            Ok(PreTokenizer.Metaspace { replacement, prependScheme, split })
        }
        "Digits" => {
            let individualDigits = obj.get("individual_digits").andThen(func(v) { v.asBool() }).unwrapOr(false)
            Ok(PreTokenizer.Digits { individualDigits })
        }
        "Punctuation" => {
            let behavior = parseSplitBehavior(obj.get("behavior").andThen(func(v) { v.asStr() }).unwrapOr("Isolated"))
            Ok(PreTokenizer.Punctuation { behavior })
        }
        "Whitespace" => {
            let re = compilePreRegex(r"\w+|[^\w\s]+")?
            Ok(PreTokenizer.Whitespace { regex: re })
        }
        "WhitespaceSplit" => Ok(PreTokenizer.WhitespaceSplit)
        "BertPreTokenizer" => Ok(PreTokenizer.Bert)
        other => Err(Error.new(ErrorKind.UnsupportedPreTokenizer, format("unsupported HF pre_tokenizer `{other}`")))
    }
}

func parseHfPostProcessor(val: &Value, vocab: &HashMap<string, uint32>) -> Result<PostProcessor> {
    let Some(obj) = val.asObject() else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("post_processor must be a JSON object")))
    }
    let Some(ty) = obj.get("type").andThen(func(v) { v.asStr() }) else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("post_processor missing `type`")))
    }
    match ty {
        "Sequence" => {
            var steps: Vec<PostProcessor> = Vec.new()
            if let Some(arr) = obj.get("processors").andThen(func(v) { v.asArray() }) {
                var i: uint = 0
                while i < arr.len() {
                    if !arr[i].isNull() {
                        steps.push(parseHfPostProcessor(&arr[i], vocab)?)
                    }
                    i += 1
                }
            }
            Ok(PostProcessor.Sequence(steps))
        }
        "ByteLevel" => Ok(PostProcessor.ByteLevel)
        "TemplateProcessing" => {
            var specials: HashMap<string, (uint32, string)> = HashMap.new()
            if let Some(spObj) = obj.get("special_tokens").andThen(func(v) { v.asObject() }) {
                for (name, v) in spObj.iter() {
                    if let Some(sObj) = v.asObject() {
                        let idOpt = sObj.get("ids").andThen(func(a) { a.asArray() })
                            .andThen(func(arr) { if arr.isEmpty() { None } else { arr[0].asU64() } })
                        let tokStr = sObj.get("tokens").andThen(func(a) { a.asArray() })
                            .andThen(func(arr) { if arr.isEmpty() { None } else { arr[0].asStr() } })
                            .unwrapOr(name.asStr())
                        if let Some(id) = idOpt {
                            specials.insert(name.clone(), (id as uint32, String.from(tokStr)))
                        }
                    }
                }
            }
            let single = parseTemplateList(obj.get("single"), &specials, vocab)
            let pair = parseTemplateList(obj.get("pair"), &specials, vocab)
            Ok(PostProcessor.Template { single, pair })
        }
        "BertProcessing" => {
            let (sepTok, sepId) = parsePairTuple(obj.get("sep"))?
            let (clsTok, clsId) = parsePairTuple(obj.get("cls"))?
            Ok(PostProcessor.Bert { clsId, clsToken: clsTok, sepId, sepToken: sepTok })
        }
        "RobertaProcessing" => {
            let (sepTok, sepId) = parsePairTuple(obj.get("sep"))?
            let (clsTok, clsId) = parsePairTuple(obj.get("cls"))?
            Ok(PostProcessor.Roberta { clsId, clsToken: clsTok, sepId, sepToken: sepTok })
        }
        other => Err(Error.new(ErrorKind.UnsupportedPostProcessor, format("unsupported HF post_processor `{other}`")))
    }
}

func parsePairTuple(valOpt: Option<&Value>) -> Result<(string, uint32)> {
    let Some(arr) = valOpt.andThen(func(v) { v.asArray() }) else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("expected [token, id] array in post_processor")))
    }
    if arr.len() < 2 {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("expected [token, id] array of length 2")))
    }
    let Some(tok) = arr[0].asStr() else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("post_processor token must be a string")))
    }
    let Some(id) = arr[1].asU64() else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("post_processor id must be an integer")))
    }
    Ok((String.from(tok), id as uint32))
}

func parseTemplateList(
    valOpt: Option<&Value>,
    specials: &HashMap<string, (uint32, string)>,
    vocab: &HashMap<string, uint32>,
) -> Vec<TemplateItem> {
    var out: Vec<TemplateItem> = Vec.new()
    let Some(arr) = valOpt.andThen(func(v) { v.asArray() }) else { return out }
    var i: uint = 0
    while i < arr.len() {
        if let Some(entry) = arr[i].asObject() {
            if let Some(seqObj) = entry.get("Sequence").andThen(func(v) { v.asObject() }) {
                let idStr = seqObj.get("id").andThen(func(v) { v.asStr() }).unwrapOr("A")
                let seqIndex: uint8 = if idStr == "B" { 1 } else { 0 }
                let typeId = seqObj.get("type_id").andThen(func(v) { v.asU64() }).unwrapOr(0) as uint32
                out.push(TemplateItem.Sequence { seqIndex, typeId })
            } else if let Some(spObj) = entry.get("SpecialToken").andThen(func(v) { v.asObject() }) {
                let idName = spObj.get("id").andThen(func(v) { v.asStr() }).unwrapOr("")
                let typeId = spObj.get("type_id").andThen(func(v) { v.asU64() }).unwrapOr(0) as uint32
                if let Some((tid, tok)) = specials.get(idName) {
                    out.push(TemplateItem.Special { id: *tid, token: tok.clone(), typeId })
                } else if let Some(tid) = vocab.get(idName) {
                    out.push(TemplateItem.Special { id: *tid, token: String.from(idName), typeId })
                }
            }
        }
        i += 1
    }
    out
}

func parseHfDecoder(val: &Value) -> Result<Decoder> {
    let Some(obj) = val.asObject() else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("decoder must be a JSON object")))
    }
    let Some(ty) = obj.get("type").andThen(func(v) { v.asStr() }) else {
        return Err(Error.new(ErrorKind.InvalidFormat, String.from("decoder missing `type`")))
    }
    match ty {
        "Sequence" => {
            var steps: Vec<Decoder> = Vec.new()
            if let Some(arr) = obj.get("decoders").andThen(func(v) { v.asArray() }) {
                var i: uint = 0
                while i < arr.len() {
                    if !arr[i].isNull() {
                        steps.push(parseHfDecoder(&arr[i])?)
                    }
                    i += 1
                }
            }
            Ok(Decoder.Sequence(steps))
        }
        "ByteLevel" => Ok(Decoder.ByteLevel)
        "ByteFallback" => Ok(Decoder.ByteFallback)
        "Metaspace" => {
            let repStr = obj.get("replacement").andThen(func(v) { v.asStr() }).unwrapOr("▁")
            let replacement = firstChar(repStr).unwrapOr('▁')
            let prependScheme = parsePrependScheme(obj)
            Ok(Decoder.Metaspace { replacement, prependScheme })
        }
        "Replace" => {
            let content = String.from(obj.get("content").andThen(func(v) { v.asStr() }).unwrapOr(""))
            let pattern = match obj.get("pattern").andThen(func(v) { v.asObject() }) {
                Some(p) => String.from(p.get("String").andThen(func(v) { v.asStr() }).unwrapOr(""))
                None => String.from(obj.get("pattern").andThen(func(v) { v.asStr() }).unwrapOr(""))
            }
            Ok(Decoder.Replace { pattern, content })
        }
        "Strip" => {
            let contentStr = obj.get("content").andThen(func(v) { v.asStr() }).unwrapOr(" ")
            let content = firstChar(contentStr).unwrapOr(' ')
            let start = obj.get("start").andThen(func(v) { v.asU64() }).unwrapOr(0) as uint
            let stop = obj.get("stop").andThen(func(v) { v.asU64() }).unwrapOr(0) as uint
            Ok(Decoder.Strip { content, start, stop })
        }
        "Fuse" => Ok(Decoder.Fuse)
        "WordPiece" => {
            let prefix = String.from(obj.get("prefix").andThen(func(v) { v.asStr() }).unwrapOr("##"))
            let cleanup = obj.get("cleanup").andThen(func(v) { v.asBool() }).unwrapOr(true)
            Ok(Decoder.WordPiece { prefix, cleanup })
        }
        "BPEDecoder" => {
            let suffix = String.from(obj.get("suffix").andThen(func(v) { v.asStr() }).unwrapOr("</w>"))
            Ok(Decoder.Replace { pattern: suffix, content: String.from(" ") })
        }
        other => Err(Error.new(ErrorKind.UnsupportedDecoder, format("unsupported HF decoder `{other}`")))
    }
}

func inferSpecialsFromVocab(vocab: &HashMap<string, uint32>, sp: &mut SpecialTokens) {
    if sp.bosId.isNone() {
        for cand in ["<|begin_of_text|>", "<bos>", "<s>"] {
            if let Some(id) = vocab.get(cand) { sp.bosId = Some(*id); break }
        }
    }
    if sp.eosId.isNone() {
        for cand in ["<|end_of_text|>", "<|im_end|>", "<eos>", "</s>", "<|endoftext|>"] {
            if let Some(id) = vocab.get(cand) { sp.eosId = Some(*id); break }
        }
    }
    if sp.eotId.isNone() {
        for cand in ["<|eot_id|>", "<end_of_turn>", "<|im_end|>"] {
            if let Some(id) = vocab.get(cand) { sp.eotId = Some(*id); break }
        }
    }
    if sp.clsId.isNone() {
        if let Some(id) = vocab.get("[CLS]") { sp.clsId = Some(*id) }
    }
    if sp.sepId.isNone() {
        if let Some(id) = vocab.get("[SEP]") { sp.sepId = Some(*id) }
    }
    if sp.padId.isNone() {
        for cand in ["[PAD]", "<pad>", "<|pad|>"] {
            if let Some(id) = vocab.get(cand) { sp.padId = Some(*id); break }
        }
    }
    if sp.maskId.isNone() {
        if let Some(id) = vocab.get("[MASK]") { sp.maskId = Some(*id) }
    }
}

func extractTokenContent(val: &Value) -> Option<&string> {
    if let Some(s) = val.asStr() {
        return Some(s)
    }
    if let Some(obj) = val.asObject() {
        return obj.get("content").andThen(func(v) { v.asStr() })
    }
    if let Some(arr) = val.asArray() {
        if !arr.isEmpty() {
            return extractTokenContent(&arr[0])
        }
    }
    None
}

func applyHfTokenizerConfig(
    cfgStr: &string,
    vocab: &HashMap<string, uint32>,
    specialTokens: &mut SpecialTokens,
    postProcessor: &mut PostProcessor,
    chatTemplate: &mut Option<string>,
) -> Result<()> {
    let root: Value = match json.fromStr(cfgStr) {
        Ok(v) => v
        Err(e) => return Err(Error.fromJson(e))
    }
    let Some(obj) = root.asObject() else { return Ok(()) }

    if let Some(bosStr) = obj.get("bos_token").andThen(extractTokenContent) {
        if let Some(id) = vocab.get(bosStr) { specialTokens.bosId = Some(*id) }
    }
    if let Some(eosStr) = obj.get("eos_token").andThen(extractTokenContent) {
        if let Some(id) = vocab.get(eosStr) { specialTokens.eosId = Some(*id) }
    }
    if let Some(padStr) = obj.get("pad_token").andThen(extractTokenContent) {
        if let Some(id) = vocab.get(padStr) { specialTokens.padId = Some(*id) }
    }
    if let Some(unkStr) = obj.get("unk_token").andThen(extractTokenContent) {
        if let Some(id) = vocab.get(unkStr) { specialTokens.unkId = Some(*id) }
    }

    if let Some(ctVal) = obj.get("chat_template") {
        if let Some(s) = ctVal.asStr() {
            *chatTemplate = Some(String.from(s))
        } else if let Some(arr) = ctVal.asArray() {
            // Pick `"default"` entry if present, otherwise first template entry
            var fallback: Option<string> = None
            var i: uint = 0
            while i < arr.len() {
                if let Some(entry) = arr[i].asObject() {
                    if let Some(tpl) = entry.get("template").andThen(func(v) { v.asStr() }) {
                        if fallback.isNone() { fallback = Some(String.from(tpl)) }
                        if entry.get("name").andThen(func(v) { v.asStr() }) == Some("default") {
                            *chatTemplate = Some(String.from(tpl))
                            break
                        }
                    }
                }
                i += 1
            }
            if chatTemplate.isNone() {
                *chatTemplate = fallback
            }
        }
    }

    // If tokenizer.json had no framing post-processor, honor add_bos_token / add_eos_token from config
    let isNoop = match postProcessor {
        PostProcessor.None | PostProcessor.ByteLevel => true
        _ => false
    }
    if isNoop {
        let addBos = obj.get("add_bos_token").andThen(func(v) { v.asBool() }).unwrapOr(false)
        let addEos = obj.get("add_eos_token").andThen(func(v) { v.asBool() }).unwrapOr(false)
        if addBos || addEos {
            let bosTok = obj.get("bos_token").andThen(extractTokenContent).unwrapOr("")
            let eosTok = obj.get("eos_token").andThen(extractTokenContent).unwrapOr("")
            *postProcessor = PostProcessor.BosEos {
                bosId: specialTokens.bosId,
                bosToken: String.from(bosTok),
                eosId: specialTokens.eosId,
                eosToken: String.from(eosTok),
                addBos,
                addEos,
            }
        }
    }

    Ok(())
}
