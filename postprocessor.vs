/// Post-processors: TemplateProcessing, BosEos, Bert, RoBERTa, ByteLevel.
package tokenizer

@derive(Clone, Debug)
internal enum TemplateItem {
    Sequence { seqIndex: uint8; typeId: uint32 } // 0 = $A, 1 = $B
    Special { id: uint32; token: string; typeId: uint32 }
}

@derive(Clone, Debug)
internal enum PostProcessor {
    None
    Sequence(Vec<PostProcessor>)
    Template {
        single: Vec<TemplateItem>
        pair: Vec<TemplateItem>
    }
    BosEos {
        bosId: Option<uint32>
        bosToken: string
        eosId: Option<uint32>
        eosToken: string
        addBos: bool
        addEos: bool
    }
    Bert {
        clsId: uint32
        clsToken: string
        sepId: uint32
        sepToken: string
    }
    Roberta {
        clsId: uint32
        clsToken: string
        sepId: uint32
        sepToken: string
    }
    ByteLevel
}

internal struct RawEncoded {
    ids: Vec<uint32>
    tokens: Vec<string>
    offsets: Vec<(uint, uint)>
    specialMask: Vec<uint8>
}

implement RawEncoded {
    internal func new() -> RawEncoded {
        RawEncoded {
            ids: Vec.new(),
            tokens: Vec.new(),
            offsets: Vec.new(),
            specialMask: Vec.new(),
        }
    }
}

implement PostProcessor {
    internal func process(
        &self,
        a: RawEncoded,
        b: Option<RawEncoded>,
        addSpecialTokens: bool,
        keepTokens: bool,
        keepOffsets: bool,
    ) -> Encoding {
        if !addSpecialTokens {
            return flattenRaw(a, b, keepTokens, keepOffsets)
        }
        match self {
            PostProcessor.None | PostProcessor.ByteLevel => {
                flattenRaw(a, b, keepTokens, keepOffsets)
            }
            PostProcessor.Sequence(steps) => {
                // Apply first non-noop framing processor, or flatten if none
                var i: uint = 0
                while i < steps.len() {
                    match &steps[i] {
                        PostProcessor.None | PostProcessor.ByteLevel => {}
                        other => return other.process(a, b, addSpecialTokens, keepTokens, keepOffsets)
                    }
                    i += 1
                }
                flattenRaw(a, b, keepTokens, keepOffsets)
            }
            PostProcessor.Template { single, pair } => {
                let tmpl = if b.isSome() && !pair.isEmpty() { pair.asSlice() } else { single.asSlice() }
                applyTemplate(tmpl, &a, &b, keepTokens, keepOffsets)
            }
            PostProcessor.BosEos { bosId, bosToken, eosId, eosToken, addBos, addEos } => {
                var tmpl: Vec<TemplateItem> = Vec.withCapacity(4)
                if *addBos {
                    if let Some(id) = bosId {
                        tmpl.push(TemplateItem.Special { id: *id, token: bosToken.clone(), typeId: 0 })
                    }
                }
                tmpl.push(TemplateItem.Sequence { seqIndex: 0, typeId: 0 })
                if b.isSome() {
                    tmpl.push(TemplateItem.Sequence { seqIndex: 1, typeId: 1 })
                }
                if *addEos {
                    if let Some(id) = eosId {
                        tmpl.push(TemplateItem.Special { id: *id, token: eosToken.clone(), typeId: 0 })
                    }
                }
                applyTemplate(tmpl.asSlice(), &a, &b, keepTokens, keepOffsets)
            }
            PostProcessor.Bert { clsId, clsToken, sepId, sepToken } => {
                var tmpl: Vec<TemplateItem> = Vec.withCapacity(5)
                tmpl.push(TemplateItem.Special { id: *clsId, token: clsToken.clone(), typeId: 0 })
                tmpl.push(TemplateItem.Sequence { seqIndex: 0, typeId: 0 })
                tmpl.push(TemplateItem.Special { id: *sepId, token: sepToken.clone(), typeId: 0 })
                if b.isSome() {
                    tmpl.push(TemplateItem.Sequence { seqIndex: 1, typeId: 1 })
                    tmpl.push(TemplateItem.Special { id: *sepId, token: sepToken.clone(), typeId: 1 })
                }
                applyTemplate(tmpl.asSlice(), &a, &b, keepTokens, keepOffsets)
            }
            PostProcessor.Roberta { clsId, clsToken, sepId, sepToken } => {
                var tmpl: Vec<TemplateItem> = Vec.withCapacity(6)
                tmpl.push(TemplateItem.Special { id: *clsId, token: clsToken.clone(), typeId: 0 })
                tmpl.push(TemplateItem.Sequence { seqIndex: 0, typeId: 0 })
                tmpl.push(TemplateItem.Special { id: *sepId, token: sepToken.clone(), typeId: 0 })
                if b.isSome() {
                    tmpl.push(TemplateItem.Special { id: *sepId, token: sepToken.clone(), typeId: 0 })
                    tmpl.push(TemplateItem.Sequence { seqIndex: 1, typeId: 0 })
                    tmpl.push(TemplateItem.Special { id: *sepId, token: sepToken.clone(), typeId: 0 })
                }
                applyTemplate(tmpl.asSlice(), &a, &b, keepTokens, keepOffsets)
            }
        }
    }
}

func flattenRaw(a: RawEncoded, b: Option<RawEncoded>, keepTokens: bool, keepOffsets: bool) -> Encoding {
    var tmpl: Vec<TemplateItem> = Vec.withCapacity(2)
    tmpl.push(TemplateItem.Sequence { seqIndex: 0, typeId: 0 })
    if b.isSome() {
        tmpl.push(TemplateItem.Sequence { seqIndex: 1, typeId: 1 })
    }
    applyTemplate(tmpl.asSlice(), &a, &b, keepTokens, keepOffsets)
}

func applyTemplate(
    tmpl: &[TemplateItem],
    a: &RawEncoded,
    b: &Option<RawEncoded>,
    keepTokens: bool,
    keepOffsets: bool,
) -> Encoding {
    let est = a.ids.len() + match b { Some(rb) => rb.ids.len(); None => 0 } + 4
    var ids: Vec<uint32> = Vec.withCapacity(est)
    var tokens: Vec<string> = if keepTokens { Vec.withCapacity(est) } else { Vec.new() }
    var offsets: Vec<(uint, uint)> = if keepOffsets { Vec.withCapacity(est) } else { Vec.new() }
    var typeIds: Vec<uint32> = Vec.withCapacity(est)
    var specialMask: Vec<uint8> = Vec.withCapacity(est)
    var attentionMask: Vec<uint8> = Vec.withCapacity(est)

    var ti: uint = 0
    while ti < tmpl.len() {
        match &tmpl[ti] {
            TemplateItem.Special { id, token, typeId } => {
                ids.push(*id)
                if keepTokens { tokens.push(token.clone()) }
                if keepOffsets { offsets.push((0, 0)) }
                typeIds.push(*typeId)
                specialMask.push(1)
                attentionMask.push(1)
            }
            TemplateItem.Sequence { seqIndex, typeId } => {
                let srcOpt = if *seqIndex == 0 {
                    Some(a)
                } else {
                    match b {
                        Some(rb) => Some(rb)
                        None => None
                    }
                }
                if let Some(src) = srcOpt {
                    var i: uint = 0
                    while i < src.ids.len() {
                        ids.push(src.ids[i])
                        if keepTokens && i < src.tokens.len() { tokens.push(src.tokens[i].clone()) }
                        if keepOffsets && i < src.offsets.len() { offsets.push(src.offsets[i]) }
                        typeIds.push(*typeId)
                        specialMask.push(src.specialMask[i])
                        attentionMask.push(1)
                        i += 1
                    }
                }
            }
        }
        ti += 1
    }

    Encoding.fromParts(ids, tokens, offsets, typeIds, specialMask, attentionMask)
}
