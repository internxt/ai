const LEET = { "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s" };
const LEET_RE = /(\p{L})([013457@$]+)(?=\p{L})/gu;
const SPACED_RE = /(?<!\p{L})\p{L}([ .\-_*])\p{L}\1\p{L}(?:\1\p{L})+(?!\p{L})/gu;
const REPEATED_RE = /(\p{L})\1{2,}/gu;
const WORD_RE = /\p{L}+/gu;

function isUpper(word) {
  return /\p{Lu}/u.test(word) && !/\p{Ll}/u.test(word);
}


function lowerShouting(text) {
  const words = (text.match(WORD_RE) ?? []).filter(w => [...w].length > 1);
  const capitals = words.filter(isUpper).length;
  if (capitals < 2 || 2 * capitals <= words.length) {
    return text;
  }
  return text.replace(WORD_RE, word => isUpper(word) ? word.toLowerCase() : word);
}


export function normalizeText(text) {
  text = text
    .replace(LEET_RE, (_, letter, run) => {
      const letters = [...run].map(c => LEET[c]).join("");
      return letter + (isUpper(letter) ? letters.toUpperCase() : letters);
    })
    .replace(SPACED_RE, (match, separator) => match.replaceAll(separator, ""))
    .replace(REPEATED_RE, "$1");
  return lowerShouting(text);
}
