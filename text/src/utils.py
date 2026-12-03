import json


def loadJSON(jsonpath: str) -> dict:
    with open(jsonpath, "r", encoding="utf-8") as openfile:
        json_object = json.load(openfile)
    return json_object
