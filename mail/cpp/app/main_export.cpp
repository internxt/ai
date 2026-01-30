#include <emscripten/emscripten.h>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <sstream>
#include <vector>
#include <string>
#include <cctype>
#include <string.h>
#include <map>
#include <utility>
#include <unicode/unistr.h>
#include <unicode/uchar.h>
#ifdef __cplusplus

using namespace std;


inline const vector<string> SPECIAL = {"!", ",", ".", "?", "¿", "¡", ";","/","\\","%",":","[","]","(",")","_","=","+","*","&","·","@","$","#","~","-","^",">","<","0","1","2","3","4","5","6","7","8","9"};


void removeNonPrintable(string& input) {
    size_t j = 0;
    for (size_t i = 0; i < input.size(); ++i) {
        char c = input[i];
        if (isprint(static_cast<unsigned char>(c)) || static_cast<unsigned char>(c)  >= 128) {
            input[j++] = c;
        }
    }
    input.resize(j);
}


void replaceAB(string &text, const string& A, const string& B) {
    if (A.empty()) return;
    
    size_t pos = 0;
    while ((pos = text.find(A, pos)) != string::npos) {
        text.replace(pos, A.size(), B);
        pos += B.size();
    }
}


map<string,int> vocabRead(string parse){
    map<string,int> output;
    size_t pos = 0;
    while((pos = parse.find("\n",pos)) != string::npos){
        size_t pos2 = parse.find("\n",pos+1);
        string s = parse.substr(pos,pos2-pos);
        size_t tpos = s.find(": ");
        if (tpos != string::npos) {
            string key = s.substr(0, tpos);
            string value = s.substr(tpos + 1);
            replaceAB(key," ","");
            replaceAB(key,"\n","");
            replaceAB(value," ","");
            replaceAB(value,",","");
            replaceAB(value,"\n","");
            output[key] = stoi(value);
        }
        pos = pos+1;
    }
    return output;
}


vector<pair<string,string>> mergesRead(string parse){
    vector<pair<string,string>>  output;
    size_t pos = 0;
    while((pos = parse.find("\n",pos)) != string::npos){
        size_t pos2 = parse.find("\n",pos+1);
        string s = parse.substr(pos,pos2-pos);
        size_t tpos = s.find(" ");
        if (tpos != string::npos) {
            string v1 = s.substr(0, tpos);
            string v2 = s.substr(tpos + 1);
            replaceAB(v1," ","");
            replaceAB(v1,"\n","");
            replaceAB(v2," ","");
            replaceAB(v2,"\n","");
            output.push_back({v1,v2});
        }
        pos = pos+1;
    }
    return output;
}   


vector<string> breakSentence(string sentence) {
    stringstream ss(sentence);
    string word;
    vector<string> words;
    while (ss >> word) {
        words.push_back(word);
    }
    return words;
}


vector<string> breakWordSentence(string sentence){
    vector<string> output;
    vector<string> wordList = breakSentence(sentence);
    
    for (const auto& word : wordList){
        icu::UnicodeString uword = icu::UnicodeString::fromUTF8(word);
        
        for (int32_t i = 0; i < uword.length(); ++i) {
            UChar32 c = uword.char32At(i);
            if (u_hasBinaryProperty(c, UCHAR_EMOJI)) {
                output.push_back("<emoji>");
            } else {
                icu::UnicodeString uchar(c);
                string char_str;
                uchar.toUTF8String(char_str);
                output.push_back(char_str);
            }
            if (U16_IS_LEAD(uword[i])) ++i;
        }
        output.push_back("</w>");
    }
    return output;
}


void normalize(string &text){
    removeNonPrintable(text);
    replaceAB(text,"\"", "");
    replaceAB(text,"\n", " ");
    replaceAB(text,"\t", " ");
    for(int i=0;i<SPECIAL.size();i++){
        replaceAB(text,SPECIAL[i]," "+SPECIAL[i]+" ");
    }
    transform(text.begin(), text.end(), text.begin(),
    [](unsigned char c){ return tolower(c); });
}


void applyMergeRule(vector<string> &full_words, pair<string,string> rule){
    bool cond = true;
    int ind = 0;
    while(cond){
        if(full_words[ind] == rule.first && full_words[ind+1] == rule.second){
            full_words[ind] = rule.first+rule.second;
            full_words.erase(full_words.begin() + ind + 1);
        }
        if (ind == full_words.size()){
            cond = false;
        }  
        ind++;
    }
}


void removeW(vector<string> &text){
    auto it = find(text.begin(), text.end(), "</w>");
    while( it != text.end()){
        text.erase(it);
        it = find(it, text.end(), "</w>");
    }
}


void assignTokens(vector<int> &output,  vector<float> &mask, map<string,int> vocabulary, vector<string> words, int finalSize){
    output.push_back(vocabulary["<s>"]);
    mask.push_back(0.0);
    int numWords = words.size();
    for(int i=0; i<numWords; i++){
        if(vocabulary.count(words[i])){
            output.push_back(vocabulary[words[i]]);
        }
        else{
            output.push_back(vocabulary["<unk>"]);
        }
        mask.push_back(0.0);
    }
    output.push_back(vocabulary["</s>"]);
    mask.push_back(0.0);

    if(finalSize > output.size()){
        int recorrido =  finalSize-output.size();
        for(int i=0; i<recorrido; i++){
            output.push_back(vocabulary["<pad>"]);
            mask.push_back(-1e6);
        }
    }

    if(finalSize < output.size()){
        output.resize(finalSize);
        mask.resize(finalSize);
    }
}


void bpeTokenizer(vector<int> &output, vector<float> &mask, string text, string vocabPath, string mergesPath, int finalSize){
    map<string,int> vocabulary = vocabRead(vocabPath);
    vector<pair<string,string>> merges = mergesRead(mergesPath);
    int nrules = merges.size();
    normalize(text);
    vector<string> words = breakWordSentence(text);
    int nwords = words.size();
    for(int i=0;i<nrules;i++){
        pair<string,string> rule = merges[i];
        applyMergeRule(words, rule);
    }
    removeW(words);
    assignTokens(output, mask, vocabulary, words, finalSize);
}

extern "C" {
EMSCRIPTEN_KEEPALIVE 
void tokenizer(int* tokens, float* mask, char* texto, char* vocabPath, char* mergePath, int finalsize){
        vector<int> tokenscpp;
        vector<float> maskcpp;
        bpeTokenizer(tokenscpp, maskcpp, texto, vocabPath, mergePath, finalsize);
        for(int i=0; i< tokenscpp.size(); i++){
            tokens[i] = tokenscpp[i];
            mask[i] = maskcpp[i];
        }
    }
}
#endif
// emcc -O3 -I/usr/include/unicode app/main_export.cpp -o tokenizer.js -s WASM=1 -s ENVIRONMENT=web -s ALLOW_MEMORY_GROWTH=1 -s ASSERTIONS=1 -s EXPORTED_FUNCTIONS='["_tokenizer", "_malloc", "_free"]' -s EXPORTED_RUNTIME_METHODS='["ccall", "cwrap", "getValue", "setValue", "UTF8ToString", "stringToUTF8", "lengthBytesUTF8"]' -s USE_ICU=1
