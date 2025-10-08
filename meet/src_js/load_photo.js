const session = await ort.InferenceSession.create('./Encoder.onnx');
const session2 = await ort.InferenceSession.create('./Decoder.onnx');
const scale = 2;
console.log("Onnx sessions loaded!")

document.getElementById("imageInput").addEventListener("change", function(event) {
    const file = event.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = function(e) {
        document.getElementById("originalImage").src = e.target.result; // Show image
    };
    reader.readAsDataURL(file);
});


document.getElementById("processButton").addEventListener("click",   async () => { // Convert to PNG base64
    const imgElement = document.getElementById("originalImage");
    // Convert the image to a tensor
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    const height = imgElement.offsetHeight
    const width = imgElement.offsetWidth
    canvas.width = width;   
    canvas.height = height;
    ctx.drawImage(imgElement, 0, 0,width, height);

    const imageData = ctx.getImageData(0, 0, width, height);
    const datta = imageData.data; // Raw pixel data (RGBA)
    let floatArray =Float32Array.from(datta);
    const tensor = new ort.Tensor("float32",floatArray,[1,height,width,4])
    const input = { 
        input: tensor
    };
    let startTime = new Date();
    const results = await session.run(input);
    let endTime = new Date();
    console.log("Encoding time: ",endTime-startTime," ms")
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
    console.log("Decoding time: ",endTime_dec-startTime_dec," ms");
    console.log("ONNX Model Output:", results2.output.data);

    // Create a canvas
    const canvas2 = document.createElement("canvas");
    canvas2.width = width;
    canvas2.height = height;
    const ctx2 = canvas2.getContext("2d");
    // Create an ImageData object
    const imageData2 = ctx2.createImageData(width, height);
    imageData2.data.set(decoded_image);
    ctx2.putImageData(imageData, 0, 0);

    // Convert canvas to image and set it in <img> tag
    const img = document.getElementById("processedImage");
    img.src = canvas2.toDataURL("image/png");})