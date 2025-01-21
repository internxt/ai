#include <iostream>
#include <algorithm>
#include <sstream>
#include <vector>
#include <string>
#include <cctype>
#include <string.h>
#include <map>

using namespace std;
vector<string> APOSTROPHES = {"'s","'es","'d","'est","'ed","'nt","'ll","'t","'n","'st"};
vector<string> PUNCTUATION = {"!",",",".","?","¿","¡","-",";","/","%",":","[","]","(",")","^","_","\\",">","<","=","+","*","&","·","@","$","#","~"};

void removeNonPrintable(string& input) {
    size_t j = 0;
    for (size_t i = 0; i < input.size(); ++i) {
        char c = input[i];
        if (isprint(static_cast<unsigned char>(c)) || c == '\n' || c == '\t') {
            input[j++] = c;
        }
    }
    input.resize(j);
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

vector<vector<string>> breakWordSentence(string sentence){
    vector<vector<string>> output;
    vector<string> wordList = breakSentence(sentence);
    int nwords = wordList.size();
    for (int i = 0; i< nwords; i++){
        vector<string> brokenWord;
        int lenword = wordList[i].size();
        for(int j = 0; j< lenword; j++){
            char single = wordList[i][j];
            string toAdd(1,single);
            brokenWord.push_back(toAdd);
        }
        output.push_back(brokenWord);
    }
    return output;
}

void replaceAB(string &text, string A, string B){
    bool cont =  true;
    size_t lenA = A.size();
    size_t lenB = B.size();
    size_t found = 0;
    while (cont){
        if (found == 0)
            found = text.find(A);
        else{
            found = text.find(A,found+lenB);
        }
        if (found!=string::npos){
            text.replace(found,lenA,B,0,lenB);
        }
        else{
            cont= false;
        }
    }
}

void tokenize(string &text){
    removeNonPrintable(text);
    replaceAB(text,"\n","");
    for(int i=0;i<10;i++){
        replaceAB(text,to_string(i)," "+to_string(i));
    }
    for(int i=0;i<APOSTROPHES.size();i++){
        replaceAB(text,APOSTROPHES[i]," "+APOSTROPHES[i]);
    }
    for(int i=0;i<PUNCTUATION.size();i++){
        replaceAB(text,PUNCTUATION[i]," "+PUNCTUATION[i]+" ");
    }
    transform(text.begin(), text.end(), text.begin(),
    [](unsigned char c){ return tolower(c); });
}

void findMergeAB(vector<string> &wordVector, string A, string B ){
    int i = 0;
    auto iter = wordVector.begin();
    bool go = true;
    while(go){
        if (*iter == A && *(iter+1) == B && iter+1<wordVector.end()){
            *iter = A+B;
            iter = wordVector.erase(iter+1);
        }
        else{
            iter++;
            i++;
        }
        if (i+2 > wordVector.size()){
            go = false;
        }
    }
}

vector<int> assignTokens(vector<vector<string>> brokenWords, map<string,int> vocabulary){
    vector<int> numericTokens;
    int numWords = brokenWords.size();
    for(int i=0; i<numWords; i++){
        int numTokensi = brokenWords[i].size();
        for(int j=0;j<numTokensi;j++){
            try{
                int toAdd = vocabulary.at(brokenWords[i][j]);
                numericTokens.push_back(toAdd);
            }
            catch(...){
                int toAdd = vocabulary["[UNK]"];
                numericTokens.push_back(toAdd);
            }
        }
    }
    return numericTokens;
}


vector<int> bpeTokenizer(string text, map<string,int> vocab, vector<string> rules){
    tokenize(text);
    vector<vector<string>> words = breakWordSentence(text);
    int nwords = words.size();
    int nrules = rules.size();
    for(int i=0;i<nrules;i++){
        string rule = rules[i];
        vector<string> particles = breakSentence(rule);
        string particleA = particles[0];
        string particleB = particles[1];
        for(int j=0;j<nwords;j++){
            vector<string> &brokenWord = words[j];
            findMergeAB(brokenWord,particleA,particleB);
        }
    }
    vector<int> numericTokens = assignTokens(words,vocab);
    return numericTokens;
}

void bpeTokenizerC(int* output, char* textPtr, char** vocabStrPtr, char** rulesJsonPtr, int nrules, int nvocab, int finalsize){
    string text(textPtr);
    vector<string> rulesJson;
    for(int i=0;i<nrules;i++){ 
        string rulei(rulesJsonPtr[i]);
        rulesJson.push_back(rulei);
    }

    vector<string>vocabStr;
    for(int i=0;i<nvocab;i++){ 
        string vocai(vocabStrPtr[i]);
        vocabStr.push_back(vocai);
    }

    tokenize(text);
    vector<vector<string>> words = breakWordSentence(text);
    int nwords = words.size();
    for(int i=0;i<nrules;i++){
        string rule(rulesJsonPtr[i]);
        vector<string> particles = breakSentence(rule);
        string particleA = particles[0];
        string particleB = particles[1];
        for(int j=0;j<nwords;j++){
            vector<string> &brokenWord = words[j];
            findMergeAB(brokenWord,particleA,particleB);
        }
    }
    int numWords = words.size();
    int k= 0;
    for(int i=0; i<numWords; i++){
        int numTokensi = words[i].size();
        for(int j=0;j<numTokensi;j++){
            string searchToken = words[i][j];
            auto it = find(vocabStr.begin(), vocabStr.end(), searchToken);
            if (it != vocabStr.end()){
                int index = distance(vocabStr.begin(),it);
                output[k] = index;
            }
            else{
                output[k] = nvocab-1;
            }
            k++;
            if (k == finalsize){  
                break;
            }
        }
        if (k == finalsize){  
            break;
        }
    }

    try{    
        if(k<finalsize){
            auto it = find(vocabStr.begin(), vocabStr.end(), "</w>");
            int index = distance(vocabStr.begin(),it);
            int miss = finalsize-k;
            for(int j=k;j<k+miss;j++){
                output[j] = index;
            }
        }
    }
    catch(...){
        NULL;
    }
}

int main(){
    int len = 160;
    int nrules = 5930;
    int nwords = 6000;
    char txt[] = "Hola I think We should do something about it";
    map<string, int> numTok = {{"ho",0},{"la",1},{"hola",2},{"ga",3},{"br",4},{"!",5},{"me",6},{"</w>",7},{"[UNK]",8}};
    vector<string> reglas = {"h o","l a","ho la","g a","b r"};
    vector<int> salida = bpeTokenizer(txt,numTok,reglas);

    char tchar[] = " in";

    char** reglaschar = (char**)malloc(nrules*sizeof(char*));
    char line[512];   
    FILE *file = fopen("/path/to/your/rules/csv", "r");
    if (!file) {
        perror("Error opening file");
        return 1;
    }
    int row = 0;
    while (fgets(line, sizeof(line), file) && row < nrules) {
        int number;
        char buffer[256];
        if (sscanf(line, "%d,%255[^\n]", &number, buffer) == 2) {
            reglaschar[row] = (char*)malloc(256*sizeof(char));
            if (reglaschar[row] == NULL) {
                perror("Memory allocation failed");
                return 1;
            }
            strcpy(reglaschar[row], buffer);
            row++;
        }
    }
    fclose(file);

    char** vocab = (char**)malloc(nwords*sizeof(char*));
    FILE *file2 = fopen("/path/to/your/vocab/csv", "r");
    if (!file2) {
        perror("Error opening file");
        return 1;
    }
    int row2 = 0;
    while (fgets(line, sizeof(line), file2) && row2 < nwords) {
        int number;
        char buffer[256];
        if (sscanf(line, "%255[^,],%d", buffer, &number)== 2) {
            vocab[row2] = (char*)malloc(256*sizeof(char));
            if (vocab[row2] == NULL) {
                perror("Memory allocation failed");
                return 1;
            }
            
            strcpy(vocab[row2], buffer);
            row2++;
        }
    }
    fclose(file2);

    int* output = (int*)malloc(len * sizeof(int));
    bpeTokenizerC(output,tchar,vocab,reglaschar,nrules,nwords,len);

    for(int j=0; j<10;j++){
        cout << output[j]<< "\n";
    }

    return 0;
}

