document.getElementById("startButton").addEventListener("click", function() {setupWebcam();});
document.getElementById("stopButton").addEventListener("click", function() {stopWebcam();});

const session = await ort.InferenceSession.create('Encoder.onnx');
const session2 = await ort.InferenceSession.create('Decoder.onnx');
const session3 = await ort.InferenceSession.create('Gamma.onnx');
const checkEnh = document.getElementById("enhance");
let tagen = checkEnh.checked;
let gamma = 1.0

if (!navigator.gpu) {
    console.warn("WebGPU is not supported in this browser.");
    session.executionProviders = ["wasm"];
    session2.executionProviders = ["wasm"];
  } else {
    console.log("WebGPU is supported!");
    session.executionProviders = ["webgl"];
    session2.executionProviders = ["webgl"];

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
    console.log("width", width);
    console.log("height", height);
    canvas.width = width;
    canvas.height = height;
    ctx.drawImage(video, 0, 0, width, height);
    const imageData = ctx.getImageData(0, 0, width, height);
    const video_data = imageData.data
    let startTime = new Date();
    let floatArray = js2py(video_data,width,height);
    let endTime = new Date();
    console.log("Parsing frame to onnx requires: ",endTime-startTime," ms")
    const tensor = new ort.Tensor("float32",floatArray,[1,4,height,width]);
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
    const encoded_tensor = new ort.Tensor("float32",encoded_image,[1,4,height/2,width/2]);
    // Run the decoding model
    
    const input_decoder = { 
        input: encoded_tensor
    };
    let startTime_dec = new Date();
    const results2= await session2.run(input_decoder);
    let endTime_dec = new Date();
    const decoded_image = results2.output.data
    console.log("Decoding time",endTime_dec-startTime_dec," ms");
    renderImage(decoded_image, height, width,gamma);
};


/**
 * Renders the output from the ONNX decoder
 * @param {ort.Tensor} tensorData  The output tensor from the ONNX decoder
 * @param {Number} height height of the image
 * @param {Number} width width of the image
 * @param {Number} gamma gamma correction factor
 */
function renderImage(tensorData, height, width, gamma) {
    const channels = 4;
    // Create an ImageData object
    const canvas = document.getElementById('decoded');
    const ctx = canvas.getContext('2d');
    canvas.width = width;
    canvas.height = height; 
    let imageDecoded = ctx.createImageData(width, height); 
    let imageData = imageDecoded.data;
    let startTime = new Date();
    imageData = py2js(imageData,tensorData,width,height);
    let endTime = new Date();
    console.log("Parsing frame from onnx requires: ",endTime-startTime," ms");
    // Put image data to canvas
    ctx.putImageData(imageDecoded, 0, 0);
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


function js2py_loop(data,width,height){
    const channels = 4;
    let floatArray = new Float32Array(width * height * channels); 
    for (let j=0;j<width;j++){
        for (let k=0;k<height;k++){
            for (let i=0;i<channels;i++){
                floatArray[k+j*height+i*width*height] = data[i+k*channels+j*channels*height];
            }
        }
    }
    return floatArray;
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


function py2js_loop(data,tensorData,width,height){
    const channels = 4;
    for (let j=0;j<width;j++){
        for (let k=0;k<height;k++){
            for (let i=0;i<channels;i++){
                data[i+k*channels+j*channels*height] = 255*(tensorData[k+j*height+i*width*height]/255)**gamma;
            }
        }
    }
    return data;
}