let sessionFull = null;
const LENTOKENS = 300;
try {
  sessionFull= await ort.InferenceSession.create("spam.onnx");
  sessionFull.executionProviders = ["wasm"];
  console.log("Full Model loaded!");
} catch (e) {
  console.error("Failed to load full model:", e);
}
const rules = await loadCSV("wiki_rules_7000.csv");
const vocab = await loadCSV("wiki_vocab_7000.csv");
// const rules = await loadCSV("enron_rules_8000.csv");
// const vocab = await loadCSV("enron_vocab_8000.csv");
const finalVocab = vocab.map( value => value.length == 2 ? value[0] : "," );
const finalRules = rules.map( value => value[1]);
console.log("The vocabulary is: ",finalVocab);
console.log("The corresponding merging rules are: ", finalRules);

async function loadCSV(path) {
  const response = await fetch(path);
  const text = await response.text();
  const rows = text.trim().split('\n').map(row => row.split(','));
  return rows;
}

function allocateUTF8(str) {
  const len = lengthBytesUTF8(str) + 1;
  // const len = str.length + 1;
  const ptr = _malloc(len);
  stringToUTF8(str, ptr, len);
  return ptr;
}

function allocateCStringArray(array) {
  const ptrs = array.map(str => allocateUTF8(str));
  const ptrSize = 4; 
  const arrayPtr = _malloc(ptrs.length * ptrSize);
  for (let i = 0; i < ptrs.length; i++) {
    setValue(arrayPtr + i * ptrSize, ptrs[i], 'i32');
  }
  return { arrayPtr, ptrs };
}

function runTokenizer(text,vocab,rules,outputSize) {
  const ptrSize = 4; 
  const outputPtr = _malloc(outputSize * ptrSize); 
  const textPtr = allocateUTF8(text, Module);

  const { arrayPtr: vocabPtr, ptrs: vocabStrPtrs } = allocateCStringArray(vocab);
  const { arrayPtr: rulesPtr, ptrs: rulesStrPtrs } = allocateCStringArray(rules);
  console.log("Tokenizing...");
  _bpeTokenizer(
    outputPtr,
    textPtr,
    vocabPtr,
    rulesPtr,
    rules.length,
    vocab.length,
    outputSize
  );
  console.log("Tokenizer finished");
  console.log("Writing solution")
  const output = [];
  for (let i = 0; i < outputSize; i++) {
    output.push(HEAP32[(outputPtr >> 2) + i]);
  }
  _free(outputPtr);
  _free(textPtr);
  vocabStrPtrs.forEach(ptr => _free(ptr));
  _free(vocabPtr);
  rulesStrPtrs.forEach(ptr => _free(ptr));
  _free(rulesPtr);
  return output;
}

document.getElementById("evaluate").addEventListener("click", function() { spamOrHam();});

  async function spamOrHam(){
    const dire = document.getElementById("sender").value;
    const head = document.getElementById("header").value;
    const content = document.getElementById("subject").value;
    console.time("Token");
    const message = "subject: "+head+"\n"+content
    console.log(message);
    const outputTokens = runTokenizer(message, finalVocab, finalRules, LENTOKENS);
    console.timeEnd("Token")
    console.log("Texto tokenizado:",outputTokens)
    const tensor = new ort.Tensor("int64",outputTokens,[1,LENTOKENS]);
    const input = { 
        input: tensor
    };
    console.time("Inferencia")
    const running = await sessionFull.run(input);
    console.timeEnd("Inferencia")
    const spam= running.output.data;
    let result = document.getElementById("result");
    console.log("Salida del modelo: ", spam);
    if(spam[0]>spam[1]){ // During training [1,0] is ham and [0,1] is spam, check ../src/trainers.py line 86
      result.innerHTML= "The mail is good quality ham :)";
    }
    else{
      result.innerHTML= "The mail is bad rotten spam :(";
    }
}
