import os
import click
from .constants import *
from .utils import loadJSON
from .dataset import scrap_wiki


@click.group()
def main():
    """CLI interface for the illicit content detector: safe, terrorism, drugs and weapons"""


@click.command()
@click.option("--terms", help="JSON with lists of search terms, one per group", required=True)
@click.option("--out", "out_folder", help="Folder where a subfolder per group is created", default=os.path.join(DATA_DIR, "wiki"))
@click.option("--lang", help="Wiki language", default="en")
@click.option("--api_url", help="MediaWiki API of another wiki, e.g. https://es.wikinews.org/w/api.php", default="")
@click.option("--nresults", help="Articles saved per search term", default=5)
def buildWiki(terms: str, out_folder: str, lang: str, api_url: str, nresults: int):
    """Scraps wikipedia (or wikinews) articles for the safe class"""
    groups = loadJSON(terms)
    for group, group_terms in groups.items():
        print("*" * 20)
        print("Scraping group: " + group)
        print("*" * 20)
        scrap_wiki(group_terms, os.path.join(out_folder, group), lang, api_url, nresults)


main.add_command(buildWiki)

if __name__ == "__main__":
    main()
