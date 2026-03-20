import { AutoTokenizer} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.6.1';
import { pipeline } from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.7.3';
import { detect } from 'https://cdn.jsdelivr.net/npm/tinyld@1.0.4/+esm';

const tokenizer = await AutoTokenizer.from_pretrained('roberta-base');
const modelName = "onnx/finetuned_120925_01_4_350.onnx"
let sessionFull = null;
try {
  sessionFull= await ort.InferenceSession.create(modelName);
  sessionFull.executionProviders = ["wasm"];
  console.log("Full Model loaded!: "+modelName);
} catch (e) {
  console.error("Failed to load full model:", e);
}

async function  translate(text,lang){
  let tr_message = text;
  let out = '';
  if(lang == 'es'){
    const pipees = await pipeline("translation", 'Xenova/opus-mt-es-en');
    out = await pipees(text);
    tr_message = out[0].translation_text;
  }
  if(lang == 'fr'){
    const pipefr = await pipeline("translation", 'Xenova/opus-mt-fr-en');
    out = await pipefr(text);
    tr_message = out[0].translation_text;
  }
    if(lang == 'de'){
    const pipede = await pipeline("translation", 'Xenova/opus-mt-de-en');
    out = await pipede(text);
    tr_message = out[0].translation_text;
  }
  return tr_message;
}

async function  runTokenizer(text) {
const { input_ids } = await tokenizer(text);
const target_copy = Object.assign({}, input_ids);
  return target_copy.ort_tensor;
}

document.getElementById("evaluate").addEventListener("click", function() { spamOrHam();});

async function spamOrHam(){
  const LENTOKENS = 350;
  const dire = document.getElementById("sender").value;
  const head = document.getElementById("header").value;
  const content = document.getElementById("subject").value;
  let message = head+"\n"+content
  const langCode = detect(message);
  console.log(langCode);
  console.time("Translation");
  console.log('original message: '+message);
  message = await translate(message,langCode);
  console.timeEnd("Translation");
  console.log('Translated message: '+message);
  console.time("Token");
  const tensor = await runTokenizer(message);
  const tensorArray = tensor.data
  let farray = new BigInt64Array(LENTOKENS);
  for(let j=0;j<LENTOKENS;j++){
    if (j< tensor.size){
      farray[j] = tensorArray[j];
    }
    else{
      farray[j] = 1n;
    }
  }
  const ftensor = new ort.Tensor("int64",farray,[1,LENTOKENS]);
  let att = new Array(LENTOKENS);
  for(let i=0; i<LENTOKENS; i++){
    att[i] = 1;
  }
  const attention = new ort.Tensor("int64",att,[1,LENTOKENS]);
  console.log("Attention tensor: ",attention); 
  console.log("Tokens tensor:", ftensor);
  console.timeEnd("Token")
  const input = {
      input_ids: ftensor,
      attention_mask: attention,
  };
  console.time("Inferencia");
  const running = await sessionFull.run(input);
  console.timeEnd("Inferencia")
  const spam= running.logits.data;
  let result = document.getElementById("result");
  console.log("Salida del modelo: ", spam);
  if(spam[0]>spam[1]){ // During training [1,0] is ham and [0,1] is spam, check ../src/trainers.py line 86
    result.innerHTML= "The mail is good quality ham :)";
  }
  else{
    result.innerHTML= "The mail is bad rotten spam :(";
  }
}
