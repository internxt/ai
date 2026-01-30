#include "utils.hpp"
using namespace std;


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


void vocabExport(string out_file,  vector<pair<string,int>> vocabulary){
    ofstream file(out_file);
    file << "{\n";
    bool first = true;
    int size = vocabulary.size();
    for (int i = 0; i<size ; i++){
        cout << "   \"" << vocabulary[i].first<< "\": " << vocabulary[i].second;
        file << "   \"" << vocabulary[i].first<< "\": " << vocabulary[i].second;
        if(i+1 != size){
            file << ",";
            file << "\n";
        } 
    }
    file << "\n}\n";
    file.imbue(locale("C.UTF-8"));
    file.close();
}


void mergesExport(string out_file, vector<string> merges){
    ofstream file(out_file);
    int size = merges.size();
    for(int i=0; i<size; i++){
        file << merges[i]<< "\n";
    }
    file.imbue(locale("C.UTF-8"));
    file.close();
}


void writeTokens(string out_file, vector<int> tokens, int size){
    ofstream file(out_file);
    for(int i=0; i<size; i++){
        file << tokens[i]<< " ";
    }
    file.close();

}


string readTxt(string file_dir){
    string output;
    ifstream f(file_dir);
    if (!f.is_open()) {
        cerr << "Error opening the file!";
        return {};
    }
    string s;
    while (getline(f, s)){
        output = output + s;   
    }
    f.close();
    return output;
}


map<string,int> vocabRead(string file_dir){
    map<string,int> output;
    ifstream f(file_dir);
    if (!f.is_open()) {
        cerr << "Error opening the file!";
        return {};
    }
    string s;
    getline(f,s);
    while (getline(f, s)){
        if(s != "}"){
            size_t pos = s.find(": ");
            if (pos != string::npos) {
                string key = s.substr(0, pos);
                string value = s.substr(pos + 1);
                replaceAB(key," ","");
                replaceAB(key,"\"","");
                replaceAB(value," ","");
                output[key] = stoi(value);
            }
        }
    }
    f.close();
    return output;
}


vector<pair<string,string>> mergesRead(string file_dir){
    vector<pair<string,string>>  output;
    ifstream f(file_dir);
    if (!f.is_open()) {
        cerr << "Error opening the file!";
        return {};
    }
    string s;
    while (getline(f, s)){
  
        size_t pos = s.find(" ");
        if (pos != string::npos) {
            string v1 = s.substr(0, pos);
            string v2 = s.substr(pos + 1);
            replaceAB(v1," ","");
            replaceAB(v2," ","");
            output.push_back({v1,v2});
        }
    }
    f.close();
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


void addInitialVocab(vector<string> chars, vector<string> &vocab){
    int sizelist = chars.size();
    int j = 0;
    for(int i=0; i<sizelist; i++){
        string local = chars[i];
        if(find(vocab.begin(),vocab.end(),local) == vocab.end()){
            vocab.push_back(local);
        }
    }
    auto loc = find(vocab.begin(), vocab.end(), "</w>");
    vocab.erase(loc);
}


void replaceAB(string &text, const string& A, const string& B) {
    if (A.empty()) return;
    
    size_t pos = 0;
    while ((pos = text.find(A, pos)) != string::npos) {
        text.replace(pos, A.size(), B);
        pos += B.size();
    }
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
