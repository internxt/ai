document.getElementById("startButton").addEventListener("click", function() {setupWebcam();});
document.getElementById("stopButton").addEventListener("click", function() {stopWebcam();});
const session = await ort.InferenceSession.create('g_2410_02_Encoder.onnx');
const session2 = await ort.InferenceSession.create('g_2410_02_Decoder.onnx');
// const session3 = await ort.InferenceSession.create('Gamma.onnx');
const checkEnh = document.getElementById("enhance");
let tagen = checkEnh.checked;
let gamma = 1.0;
let scale = 2;

if (!navigator.gpu) {
    console.warn("WebGPU is not supported in this browser.");
    session.executionProviders = ["wasm"];
    session2.executionProviders = ["wasm"];
  } else {
    console.log("WebGPU is supported!");
    session.executionProviders = ["webgl"];
    session2.executionProviders = ["webgl"];

  }

function brightness(data,height,width){

    let lamb = 0;
    for (let y = 0; y < height; y++) {
        for (let x = 0; x< width; x++) {
            const i = (y * width + x) * 4;
            const r = data[i];
            const g = data[i + 1];
            const b = data[i + 2];
            const a = data[i + 3];
            lamb += r*0.2126+g*0.7151+b*0.0722;
        }
    }
    lamb = lamb/(width*height);
    return lamb
}

/**
 * Sets up the webcam
 */
async function setupWebcam() {
    checkEnh.disabled = true
    const video = document.getElementById('video');
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    console.log(stream);
    video.srcObject = stream;
    video.addEventListener('loadeddata', () => {
        processFrame(video);
    });
}

/**
 * Does the loop to process the frames from the webcam
 * @param {HTMLVideoElement} video video element from the webcam
 */
async function processFrame(video) {
    runonnx(video);
    requestAnimationFrame(() => processFrame(video));
}

/**
 * Runs the ONNX encoding and decoding models
 * @param {HTMLVideoElement} video video element from the webcam
 */
async function runonnx(video) {
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    const width = video.videoWidth;
    const height = video.videoHeight;
    // console.log("width", width);
    // console.log("height", height);
    canvas.width = width;
    canvas.height = height;
    ctx.drawImage(video, 0, 0, width, height);
    const imageData = ctx.getImageData(0, 0, width, height);
    const video_data = imageData.data
    let startTime = new Date();
    let floatArray = Float32Array.from(video_data)
    let endTime = new Date();
    console.log("Parsing frame to onnx requires: ",endTime-startTime," ms")
    const tensor = new ort.Tensor("float32",floatArray,[1,height,width,4])
    // Run the encoding model
    const input = { 
        input: tensor
    };
    let startTime_en = new Date();
    const results = await session.run(input);
    let endTime_en = new Date();
    console.log("Encoding time",endTime_en-startTime_en," ms")
    const encoded_image= results.output.data
    // Create decoding input tensor
    const encoded_tensor = new ort.Tensor("float32",encoded_image,[1,height/scale,width/scale,4]);
    // Run the decoding model
    const input_decoder = { 
        input: encoded_tensor
    };
    let startTime_dec = new Date();
    const results2= await session2.run(input_decoder);
    let endTime_dec = new Date();
    const decoded_image = results2.output.data
    console.log("Decoding time",endTime_dec-startTime_dec," ms");
    // Create an ImageData object
    const canvas2 = document.getElementById('decoded');
    const ctx2 = canvas2.getContext('2d');
    canvas2.width = width;
    canvas2.height = height; 
    let imageDecoded = ctx2.createImageData(width, height); 
    let imageData2 = imageDecoded.data;
    let startTime2 = new Date();
    imageData2.set(decoded_image);
    let endTime2 = new Date();
    console.log("Parsing frame from onnx requires: ",endTime2-startTime2," ms");
    // Put image data to canvas
    ctx2.putImageData(imageDecoded, 0, 0);
    console.log("Input brightness: ", brightness(video_data,height,width),", output brightness: ", brightness(decoded_image,height,width));
}

/**
 * Stops the webcam
 */
function stopWebcam() {
    
    const video = document.getElementById('video');
    video.srcObject.getTracks().forEach(track => track.stop());
    checkEnh.disabled = false;
}       

function js2py(data,width,height){
    const ptr = _malloc(data.length);
    HEAPU8.set(data, ptr);
    // Call the C++ reorder function
    _vjs2py(ptr, width, height);
    // Read back the result
    const result = HEAPU8.subarray(ptr, ptr + data.length);
    _free(ptr);
    return Float32Array.from(result);
}

function py2js(data,tensorData,width,height){
    const int8Tensor = Uint8ClampedArray.from(tensorData)
    const ptr = _malloc(int8Tensor.length);
    HEAPU8.set(int8Tensor, ptr);
    // Call the C++ reorder function
    _vpy2js(ptr, width, height);
    // Read back the result
    const result = HEAPU8.subarray(ptr, ptr + int8Tensor.length);
    data.set(result);
    _free(ptr);
    return data;
}
