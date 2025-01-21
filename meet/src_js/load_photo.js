
document.getElementById("imageInput").addEventListener("change", function(event) {
    const file = event.target.files[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = function(e) {
        document.getElementById("originalImage").src = e.target.result; // Show image
    };
    reader.readAsDataURL(file);
});

document.getElementById("processButton").addEventListener("click", async function() {
    const imgElement = document.getElementById("originalImage");
    if (!imgElement.src) {
        alert("Please upload an image first.");
        return;
    }
    // Convert the image to a tensor
    const canvas = document.createElement("canvas");
    const ctx = canvas.getContext("2d");
    let height = imgElement.offsetHeight
    let width = imgElement.offsetWidth
    canvas.width = width;   
    canvas.height = height;
    ctx.drawImage(imgElement, 0, 0,width, height);

    const imageData = ctx.getImageData(0, 0, width, height);
    const { data } = imageData; // Raw pixel data (RGBA)
    const channels = 4;

    
    let floatArray =Float32Array.from(data);
    const tensor = new ort.Tensor("float32",floatArray,[1,channels,height,width]);

    // let floatArray = new Float32Array(width * height * channels);
    // for (let j=0;j<width;j++){
    //     for (let k=0;k<height;k++){
    //         for (let i=0;i<channels;i++){
    //             floatArray[k+j*height+i*width*height] = data[i+k*channels+j*channels*height];
    //         }
    //     }
    // }
    // // Create a tensor with shape [1, 4, targetSize, targetSize] (batch, channels, height, width)
    // const tensor = new ort.Tensor("float32",floatArray,[1,4,height,width]);

    
    // Load and run ONNX model (Replace with your model URL)
    const session = await ort.InferenceSession.create('./Encoder.onnx');
    const input = { 
        image: tensor
    };
    let startTime = new Date();
    const results = await session.run(input);
    let endTime = new Date();
    console.log(endTime-startTime)
    const outputArray= results.output.data
    console.log(outputArray)
    const encoded_tensor = new ort.Tensor("float32",outputArray,[1,64,16,16]);
    console.log("HERE");
    const session2 = await ort.InferenceSession.create('./Decoder.onnx');
    const input_decoder = { 
        encoded_image: encoded_tensor,
        dummy_input: tensor,
    };
    let startTime2 = new Date();
    const results2= await session2.run(input_decoder);
    let endTime2 = new Date();
    console.log(endTime2-startTime2)
    console.log("ONNX Model Output:", results2.output.data);

    renderImage(results2.output.data, imgElement.offsetHeight, imgElement.offsetWidth);
});

function renderImage(tensorData, height, width) {
    // Create a canvas
    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d");
    const channels = 4;
    // Create an ImageData object
    const imageData = ctx.createImageData(width, height);
    imageData.data.set(tensorData);

    // const data = imageData.data; // RGBA format
    // for (let j=0;j<width;j++){
    //     for (let k=0;k<height;k++){
    //         for (let i=0;i<channels;i++){
    //             data[i+k*channels+j*channels*height] = tensorData[k+j*height+i*width*height];
    //         }
    //     }
    // }

    // Put image data on canvas
    ctx.putImageData(imageData, 0, 0);

    // Convert canvas to image and set it in <img> tag
    const img = document.getElementById("processedImage");
    img.src = canvas.toDataURL("image/png"); // Convert to PNG base64
}
