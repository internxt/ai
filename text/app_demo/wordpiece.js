const CONTROL = /\p{C}/u;
const WHITESPACE = /\s/u;
const NONSPACING_MARK = /\p{Mn}/u;
const PUNCTUATION = /[!-\/:-@\[-`{-~]|\p{P}/u;

function isChinese(c) {
  const code = c.codePointAt(0);
  return (code >= 0x4E00 && code <= 0x9FFF) || (code >= 0x3400 && code <= 0x4DBF)
    || (code >= 0x20000 && code <= 0x2A6DF) || (code >= 0x2A700 && code <= 0x2B73F)
    || (code >= 0x2B740 && code <= 0x2B81F) || (code >= 0x2B920 && code <= 0x2CEAF)
    || (code >= 0xF900 && code <= 0xFAFF) || (code >= 0x2F800 && code <= 0x2FA1F);
}


export async function loadWordPiece(path) {
  const response = await fetch(path);
  return new WordPiece(await response.json());
}


export class WordPiece {

  constructor(json) {
    if (json.normalizer?.type !== "BertNormalizer" || json.pre_tokenizer?.type !== "BertPreTokenizer"
        || json.model.type !== "WordPiece") {
      throw new Error("Only BertNormalizer + BertPreTokenizer + WordPiece tokenizers are supported");
    }
    this.normalizer = json.normalizer;
    this.vocab = new Map(Object.entries(json.model.vocab));
    this.unk = this.vocab.get(json.model.unk_token);
    this.prefix = json.model.continuing_subword_prefix;
    this.maxChars = json.model.max_input_chars_per_word;
    const special = json.post_processor.special_tokens;
    this.cls = special["[CLS]"].ids[0];
    this.sep = special["[SEP]"].ids[0];
    this.added = new Map();
    for (const token of json.added_tokens) {
      const content = token.normalized ? this.normalize(token.content).chars.join("") : token.content;
      const chars = Array.from(content);
      const candidates = this.added.get(chars[0]) ?? [];
      candidates.push({ chars, id: token.id });
      this.added.set(chars[0], candidates);
    }
    this.added.forEach(candidates => candidates.sort((a, b) => b.chars.length - a.chars.length));
    this.pad = json.added_tokens.find(t => t.content === "[PAD]")?.id ?? 0;
    this.tokens = new Map([...this.vocab].map(([token, id]) => [id, token]));
    json.added_tokens.forEach(t => this.tokens.set(t.id, t.content));
  }

  token(id) {
    return this.tokens.get(id);
  }

  normalize(text) {
    const { clean_text, handle_chinese_chars, strip_accents, lowercase } = this.normalizer;
    const chars = [];
    const origins = [];
    let offset = 0;
    for (let c of text) {
      const origin = [offset, offset + c.length];
      offset += c.length;
      if (clean_text) {
        if (c === "\0" || c === "�" || (CONTROL.test(c) && !"\t\n\r".includes(c))) {
          continue;
        }
        if (WHITESPACE.test(c)) {
          c = " ";
        }
      }
      let out = handle_chinese_chars && isChinese(c) ? [" ", c, " "] : [c];
      if (strip_accents ?? lowercase) {
        out = out.flatMap(x => Array.from(x.normalize("NFD")).filter(y => !NONSPACING_MARK.test(y)));
      }
      if (lowercase) {
        out = out.flatMap(x => Array.from(x.toLowerCase()));
      }
      out.forEach(x => {
        chars.push(x);
        origins.push(origin);
      });
    }
    return { chars, origins };
  }

  addedAt(chars, i) {
    for (const candidate of this.added.get(chars[i]) ?? []) {
      if (candidate.chars.every((c, j) => chars[i + j] === c)) {
        return candidate;
      }
    }
    return null;
  }

  words(chars) {
    const words = [];
    let start = -1;
    const close = i => {
      if (start >= 0) {
        words.push({ start, end: i });
      }
      start = -1;
    };
    for (let i = 0; i < chars.length;) {
      const added = this.addedAt(chars, i);
      if (added) {
        close(i);
        words.push({ start: i, end: i + added.chars.length, id: added.id });
        i += added.chars.length;
      } else if (WHITESPACE.test(chars[i])) {
        close(i);
        i++;
      } else if (PUNCTUATION.test(chars[i])) {
        close(i);
        words.push({ start: i, end: i + 1 });
        i++;
      } else {
        if (start < 0) {
          start = i;
        }
        i++;
      }
    }
    close(chars.length);
    return words;
  }

  wordPiece(chars, word) {
    const unknown = [{ id: this.unk, start: word.start, end: word.end }];
    if (word.end - word.start > this.maxChars) {
      return unknown;
    }
    const pieces = [];
    for (let start = word.start; start < word.end;) {
      let end = word.end;
      let id;
      for (; end > start; end--) {
        id = this.vocab.get((start > word.start ? this.prefix : "") + chars.slice(start, end).join(""));
        if (id !== undefined) {
          break;
        }
      }
      if (end === start) {
        return unknown;
      }
      pieces.push({ id, start, end });
      start = end;
    }
    return pieces;
  }

  encode(text, maxLength) {
    const { chars, origins } = this.normalize(text);
    const pieces = [];
    this.words(chars).forEach((word, index) => {
      const tokens = word.id !== undefined ? [word] : this.wordPiece(chars, word);
      for (const token of tokens) {
        const start = origins[token.start][0];
        const end = origins[token.end - 1][1];
        pieces.push({ id: token.id, text: text.slice(start, end), start, end, word: index });
      }
    });
    pieces.splice(maxLength - 2);
    return { ids: [this.cls, ...pieces.map(p => p.id), this.sep], pieces };
  }
}
