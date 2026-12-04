---
title: "Encoding, Tokenization, and African Languages: Why UTF-8 Matters"
description: "How Unicode encoding, normalization, and byte-level tokenization interact across Swahili, Yorùbá, and Amharic text."
publishedAt: 2025-09-29
draft: false
topics: ["African NLP", "Tokenization"]
featured: true
readingMinutes: 8
---

<p>Working on multilingual NLP for African languages has made me increasingly curious about different encoding systems, particularly how byte encoding handles the incredible diversity in writing systems across the continent. This is the first in a series of articles From <a href="https://github.com/The-African-Research-Collective">TAResCo</a> about encoding and tokenization.</p>

<p>Recently, I came across an excellent article titled <a href="https://iamvishnu.com/posts/utf8-is-brilliant-design#:~:text=The%20first%20time%20I%20learned,be%20backward%20compatible%20with%20ASCII.">“UTF-8 is a Brilliant Design,”</a> which explained why UTF-8 is such an elegant encoding scheme. This got me wondering how that same brilliance translates to African languages — especially since modern tokenizers like Byte Pair Encoding (BPE) operate on raw byte sequences.</p>

<p>African languages present a fascinating challenge for encoding systems, because the writing systems range from plain Latin scripts like Swahili to tone-heavy Latin scripts with extensive diacritics like Yorùbá, all the way to entirely non-Latin scripts like Amharic.</p>

<h2>Why ASCII Isn’t Enough</h2>

<p>Before diving into UTF-8’s advantages, it’s worth understanding why we need complex encoding systems at all. At its core, computers only understand numbers. When we want to represent text, we need a mapping system that converts characters into numbers that computers can process and store.</p>

<p><a href="https://en.wikipedia.org/wiki/ASCII#:~:text=ASCII%20(%2F%CB%88%C3%A6sk,total%20of%20128%20code%20points.">ASCII (American Standard Code for Information Interchange)</a> was the early solution to this problem. It uses exactly 7 bits to represent 128 different characters, covering basic English letters, numbers, and common symbols. While ASCII works perfectly for English text, it faces a fundamental limitation: it can only represent 128 characters total. This constraint becomes immediately apparent when working with languages that use accented characters, tone marks, or entirely different writing systems.</p>

<blockquote>Consider what happens when you try to encode the Yorùbá greeting “Ẹ káàárọ̀” using ASCII. The system simply cannot represent characters like “Ẹ” (E with dot below) or “ọ̀” (o with dot below and grave accent) because these characters don’t exist in ASCII’s limited 128-character list. This limitation led to the development of more sophisticated encoding systems that could handle the world’s linguistic diversity.</blockquote>

<h2>The Spectrum of African Writing Systems</h2>

<p>To further understand why encoding matters so much when working on multilingual NLP for African languages, we need to appreciate the remarkable diversity of writing systems across the continent.</p>

<p>I’ll broadly group them into three categories, each presenting different encoding challenges:</p>

<p><strong>1. Latin-based scripts without diacritics</strong> represent the simplest case. Languages like Swahili use familiar Latin letters that map directly to ASCII characters. When you write <em>“Habari za asubuhi” (Good morning)</em>, every character falls within ASCII’s boundaries, making encoding straightforward and efficient.</p>

<p><strong>2. Diacritic-heavy Latin scripts</strong> present a more complex challenge. Languages like Yorùbá rely heavily on tone marks and other diacritics to convey meaning. The same greeting in Yorùbá — <em>“Ẹ káàárọ̀” </em>— contains multiple characters that extend beyond ASCII’s capabilities. Each diacritic mark is important for making accurate representation crucial for preserving meaning.</p>

<p><strong>3. Non-Latin scripts</strong> represent the most encoding-intensive category. Languages like Amharic use the Ge’ez script, which bears no resemblance to Latin characters. When you write <em>“እንደምን አደሩ” (Good morning)</em>, you’re working with an entirely different character set that requires a different encoding strategy.</p>

<h2>How utf-8 works?</h2>

<p>Text encodings like <strong>UTF-16</strong> and <strong>UTF-32</strong> take a fixed-width approach to encoding. <strong>UTF-32</strong> assigns exactly 4 bytes! to every character. This makes indexing simple and direct (every character is the same size), but it’s wasteful — most texts don’t need that much space per character. <strong>UTF-16</strong> strikes a middle ground by using 2 bytes for the most common characters (including all of the Basic Multilingual Plane), but expanding to 4 bytes for rarer ones through surrogate pairs e.g <strong><em>ọ</em> &amp; ̀ in <em>“Ẹ káàárọ̀”</em></strong>. It’s more compact than UTF-32 but still less efficient for texts dominated by ASCII.</p>

<p>UTF-8 in contrast solves the encoding problem through a variable-width approach that scales storage requirements based on character complexity. Rather than treating all characters equally (as UTF-16 or UTF-32 do), UTF-8 uses a clever system.</p>

<p>Single bytes handle ASCII characters, maintaining perfect backward compatibility with existing ASCII text. Two bytes accommodate Latin letters with diacritics and many other extended characters. Three bytes cover scripts like Amharic, along with most other world writing systems. Four bytes are reserved for rare symbols, emojis, and specialized characters. UTF-8 doesn’t waste bytes on simple text, but it also doesn’t fail when encountering complex scripts.</p>

<h3><strong>Encoding in Practice</strong></h3>

<ul><li>Swahili (Latin only) : Since Swahili uses only basic Latin characters, UTF-8 encoding proves maximally efficient. The phrase “Habari za asubuhi” requires exactly 17 bytes in UTF-8 — identical to ASCII encoding. Every character maps to a single byte, demonstrating perfect efficiency. UTF-16 would require 36 bytes for the same phrase (including a 2-byte Byte Order Mark that indicates byte ordering), while UTF-32 would demand 72 bytes. For languages like Swahili, UTF-8 provides storage savings over these alternatives.</li></ul>



```python
phrase = "Habari za asubuhi"

print(len(phrase.encode("ascii")))
# 17 bytes (1 byte per character)
print(len(phrase.encode("utf-8")))
# 17 bytes (1 byte per character) similar to ascii
print(len(phrase.encode("utf-16")))
# 36 bytes: (17 characters × 2 bytes) + 2 (BOM);
# python adds a Byte Order Mark (BOM) that lets programs know the byte ordering.
print(len(phrase.encode("utf-16-le")))
# 34 bytes (2 byte per character)
print(len(phrase.encode("utf-32")))
# 72 bytes (4 byte per character) + 4 (BOM)
```

<ul><li>Yorùbá (Latin + diacritics) : The phrase “Ẹ káàárọ̀” contains a mix of basic Latin characters and complex diacritical marks. UTF-8 handles this diversity gracefully, using variable byte lengths. UTF-16, by contrast, uses exactly 2 bytes for every character regardless of complexity, resulting in 20 bytes total <strong><em>(see code snippet below) </em></strong>. While this represents a smaller overhead than with Swahili, UTF-16 still penalizes the simple Latin characters by doubling their storage requirements.</li></ul>



```python
phrase = "Ẹ káàárọ̀"

print(len(phrase.encode("ascii")))
# UnicodeEncodeError: 'ascii' codec can't encode character '\u1eb8' in position 0: ordinal not in range(128)
print(len(phrase.encode("utf-8")))
# 17 bytes (a normalized string with 8 characters will have 8 bytes)
# character Ẹ: Num bytes: 3
# character  : Num bytes: 1
# character k: Num bytes: 1
# character á: Num bytes: 2
# character à: Num bytes: 2
# character á: Num bytes: 2
# character r: Num bytes: 1
# character ọ: Num bytes: 3
# character ̀: Num bytes: 2
print(len(phrase.encode("utf-16-le")))
# 20 bytes (see how every character has the same number of bytes)
# character Ẹ: Num bytes: 2
# character  : Num bytes: 2
# character k: Num bytes: 2
# character á: Num bytes: 2
# character à: Num bytes: 2
# character á: Num bytes: 2
# character r: Num bytes: 2
# character ọ: Num bytes: 2
# character ̀: Num bytes: 2
print(len(phrase.encode("utf-32")))
# 40 bytes
```

<ul><li>Amharic (Ge’ez script — non latin) : The greeting “እንደምን አደሩ” consists of 9 characters from the Ge’ez script. UTF-8 encodes this phrase using 25 bytes, with each Amharic character typically requiring 3 bytes. Interestingly, UTF-16 actually proves slightly more efficient for this particular script, requiring only 18 bytes since Ge’ez characters fit comfortably within UTF-16’s 2-byte encoding space</li></ul>



```python
phrase = "እንደምን አደሩ" (9 characters)

print(len(phrase.encode("ascii")))
# UnicodeEncodeError: 'ascii' codec can't encode characters in position 0-4: ordinal not in range(128)
print(len(phrase.encode("utf-8")))
# 25 bytes
print(len(phrase.encode("utf-16")))
# 20 bytes
print(len(phrase.encode("utf-16-le")))
# 18 bytes
print(len(phrase.encode("utf-32")))
# 40 bytes
```

<p>However, the key insight emerges when we consider multilingual applications. UTF-16 might handle Amharic efficiently, but it penalizes Latin-based African languages like Swahili and Yorùbá by doubling or tripling their storage requirements. UTF-32 proves universally wasteful, quadrupling storage needs for Latin scripts while providing only moderate expansion for Amharic. This why All major tokenizer implementations have standardized on UTF-8 with byte-level processing. <strong>HuggingFace Tokenizers</strong>, <a href="https://github.com/openai/tiktoken/issues/388"><strong>OpenAI tiktoken</strong></a>, and <a href="https://github.com/google/sentencepiece/blob/bef4edd30d487766942e29848d20ee4200d0a328/doc/options.md?plain=1#L34"><strong>Google SentencePiece</strong></a> exclusively use UTF-8 encoding with no UTF-16 support in their core algorithms.</p>

<h2>Encoding Meets Tokenization</h2>

<p>To understand why encoding choices matter in Language model training, we need to examine how tokenizers process text. Most large language models rely on Byte Pair Encoding (BPE), a tokenization algorithm that builds vocabularies by analyzing patterns in byte sequences.</p>

<p>BPE starts by treating each individual byte as a separate token. It then iteratively identifies the most frequent pairs of adjacent tokens and merges them into single tokens. This process continues until the algorithm builds a vocabulary of predetermined size, typically containing thousands of tokens that represent common character sequences, syllables, or even entire words.</p>

<p>The crucial insight is that BPE operates on raw byte sequences, not on abstract characters. This means the underlying encoding directly influences how the algorithm perceives and processes text. Different encodings can make the same text appear completely different to the tokenization algorithm.</p>

<h2>Encoding’s Impact on Tokenization Quality</h2>

<p>The connection between encoding and tokenization becomes particularly important for African languages. The choice between UTF-8 and other encoding techniques creates effects that extend far beyond simple storage efficiency, particularly for low-resource African languages competing for space in multilingual tokenizers. To understand why this matters, we need to examine how encoding choices cascade through the entire tokenization pipeline and ultimately determine which languages are effectively tokenized.</p>

<p>When we discuss “<strong>compression</strong>” in tokenizers, we’re measuring how efficiently our learned vocabulary can represent meaningful text. Think of vocabulary as a linguistic economy where each tokenizer has a fixed budget of vocabulary slots that must be allocated across all languages in the training corpus. Even though different languages may share the same scripts (like Latin letters), each tokenizer still needs to decide how to best use its limited vocabulary space.</p>

<p>Compression refers to how much text we can pack into each token — essentially, how many characters or bytes each token represents on average. For example, if we used simple character-level tokenization, our compression rate would be very low (around 1) because each token would represent just one character. This is inefficient because we’re not taking advantage of common patterns and word structures. Instead, we want a tokenizer with a high compression ratio that can capture longer, meaningful sequences in single tokens, allowing us to represent the same text with fewer total tokens across all languages in our system.</p>



```python
def get_tokenizer_compression(string: str, token_indices: List[str]) -> float:
    num_bytes = len(bytes(string, encoding="utf-8"))
    num_tokens = len(indices)
    return num_bytes/num_tokens

get_tokenizer_compression("eastern", ["eastern"])
# compression ratio: 7.0 (This is ideal)
get_tokenizer_compression("eastern", ["e", "a", "s", "t", "e", "r", "n"])
# compression ratio: 1.0 (This is too aggresive tokenization)
```

<p>UTF-16/32 would cause what we might call <strong><em>vocabulary dilution</em></strong>. vocabulary dilution refers to a case where the vocabulary budget includes too many irrelevant base tokens leaving less room for much meaningful tokens.</p>

<p>Remember that BPE tokenization starts with individual bytes as base tokens. UTF-8 begins with a manageable list of <strong>256</strong> possible byte values, allowing the algorithm to quickly identify and merge frequent patterns that align with linguistic boundaries. UTF-16, however, would potentially require handling <strong>65,536</strong> different initial code units, forcing the tokenizer to waste thousands of precious vocabulary slots on rarely-used UTF-16 values instead of learning meaningful patterns.</p>

<p>Consider how this would play out for Yorùbá text with its tone-heavy diacritics. Under UTF-8 encoding, BPE can learn to merge byte sequences representing common tonal patterns like “á” or “ọ̀” with surrounding letters, creating efficient tokens for frequent syllables. Under UTF-16, these same diacritical marks would occupy different code unit positions, and the expanded vocabulary requirements might prevent the algorithm from discovering these linguistically meaningful merges. The result could be Yorùbá text requiring three to four times as many tokens to represent the same semantic content.</p>

<h2>Conclusion</h2>

<p>Character encoding might seem like a low-level technical detail, but it fundamentally shapes how inclusion works for languages in NLP. For African languages, with their remarkable diversity of scripts and tonal systems, UTF-8’s variable-width design provides crucial flexibility without sacrificing efficiency.</p>

<h2>References</h2>

<ul><li><a href="https://iamvishnu.com/posts/utf8-is-brilliant-design">https://iamvishnu.com/posts/utf8-is-brilliant-design</a></li><li><a href="https://www.babaonigba.com/the-beauty-of-diacritics-in-yoruba-and-the-implications-of-omitting-them/">https://www.babaonigba.com/the-beauty-of-diacritics-in-yoruba-and-the-implications-of-omitting-them/</a></li><li>https://huggingface.co/learn/llm-course/en/chapter6/5</li></ul>

[Originally published by The African Research Collective.](https://blog.taresco.org/encoding-tokenization-and-african-languages-why-utf-8-matters-6dd3318d0240)
