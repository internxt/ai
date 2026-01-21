#include "utils.hpp"

#ifndef TOKENIZE_H
#define TOKENIZE_H

using namespace std;

vector<int> assignTokens(vector<vector<string>> brokenWords, map<string,int> vocabulary);

void bpeTokenizer(int* output, char* textPtr, char** vocabStrPtr, char** rulesJsonPtr, int nrules, int nvocab, int finalsize);

#endif
