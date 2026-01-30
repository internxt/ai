#include <iostream>
#include <fstream>
#include <algorithm>
#include <sstream>
#include <vector>
#include <string>
#include <cctype>
#include <string.h>
#include <map>
#include <locale>
#include <utility>
#include <unordered_map>
#include <unicode/unistr.h>
#include <unicode/uchar.h>
#ifndef UTILS_H
#define UTILS_H

using namespace std;

inline const vector<string> SPECIAL = {"!",",",".","?","¿","¡",";","\\","/","%",":","[","]","(",")","_","=","+","*","&","·","@","$","#","~","-","^",">","<","0","1","2","3","4","5","6","7","8","9"};

struct PairHash {
    size_t operator()
    (const pair<string,string>& p) 
    const {
        return hash<string>{}(p.first) ^ (hash<string>{}(p.second) << 1);
    }
};


// Removes non printable characters from the text
void removeNonPrintable(string& input);


// Export json with vocabulary 
void vocabExport(string out_file,  vector<pair<string,int>> vocabulary);


// Writes tokenized vector into a txt file
void writeTokens(string out_file, vector<int> tokens, int size);


// Export merges rules in txt formar
void mergesExport(string out_file, vector<string> merges);

// Reads txt
string readTxt(string filePath);


// Reads JSON with vocabulary
map<string,int> vocabRead(string file_dir);


// Reads txt with merge rules
vector<pair<string,string>> mergesRead(string file_dir);


// Stores sentence in vector, each isntance is a word
vector<string> breakSentence(string sentence);


// Breaks sentence down into letters, words are sepparated with </w>
vector<string> breakWordSentence(string sentence);


// Creates an initial vocabulary from a broken sentence
void addInitialVocab(vector<string> chars, vector<string> &vocab);


// Replaces A for B in string
void replaceAB(string &text, const string& A, const string& B);


// Normalizes text, removing and isolating special characters 
void normalize(string &text);


// Given a rule, performs merges in a vector of words.
void applyMergeRule(vector<string> &full_words, pair<string,string> rule);

#endif
