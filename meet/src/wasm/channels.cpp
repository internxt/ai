#include <stdio.h>
#include <stdlib.h>
#include <emscripten/emscripten.h>

#ifdef __cplusplus
extern "C" {
#endif

EMSCRIPTEN_KEEPALIVE uint8_t* js2py(uint8_t* data, int width, int height) {
    int channels = 4;
    uint8_t*intArray;
    intArray = (uint8_t*)malloc(channels*width*height * sizeof(uint8_t));
    for (int j=0;j<width;j++){
        for (int k=0;k<height;k++){
            for (int i=0;i<channels;i++){
                intArray[k+j*height+i*width*height] = data[i+k*channels+j*channels*height];
            }
        }
    }
    return intArray;
}

EMSCRIPTEN_KEEPALIVE uint8_t* py2js(uint8_t* data, int width, int height) {
    int channels = 4;
    uint8_t* intArray;
    intArray = (uint8_t*)malloc(channels*width*height * sizeof(uint8_t));
    for (int j=0;j<width;j++){
        for (int k=0;k<height;k++){
            for (int i=0;i<channels;i++){
                intArray[i+k*channels+j*channels*height] = data[k+j*height+i*width*height];

            }
        }
    }
    return intArray;
}

EMSCRIPTEN_KEEPALIVE void vjs2py(uint8_t* data, int width, int height) {
    int channels = 4;
    uint8_t*intArray;
    intArray = (uint8_t*)malloc(channels*width*height * sizeof(uint8_t));
    for (int l=0;l<width*height*channels;l++){
        intArray[l] = data[l];
    }
    for (int j=0;j<width;j++){
        for (int k=0;k<height;k++){
            for (int i=0;i<channels;i++){
                data[k+j*height+i*width*height] = intArray[i+k*channels+j*channels*height];
            }
        }
    }
    free(intArray);
}

EMSCRIPTEN_KEEPALIVE void vpy2js(uint8_t* data, int width, int height) {
    int channels = 4;
    uint8_t*intArray;
    intArray = (uint8_t*)malloc(channels*width*height * sizeof(uint8_t));
    for (int l=0;l<width*height*channels;l++){
        intArray[l] = data[l];
    }
    for (int j=0;j<width;j++){
        for (int k=0;k<height;k++){
            for (int i=0;i<channels;i++){
                data[i+k*channels+j*channels*height] = intArray[k+j*height+i*width*height];
                }
            }
        }
    free(intArray);
}


EMSCRIPTEN_KEEPALIVE int totaldim(int width, int height) {
    return width*height*4;
}

#ifdef __cplusplus
}
#endif

// emcc -O3  channels.cpp -o channels.js -s WASM=1  -s MODULARIZE=1 -s EXPORTED_FUNCTIONS='["_py2js", "_js2py", "_malloc", "_free"]' -s EXPORTED_RUNTIME_METHODS='["ccall", "cwrap", "getValue", "setValue", "HEAPU8"]' -s ALLOW_MEMORY_GROWTH=1 -s ASSERTIONS=1 -s ENVIRONMENT=web
