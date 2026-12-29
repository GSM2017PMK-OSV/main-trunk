import json
from odysseus.compare import compare_as_dicts


def main():
    for row in compare_as_dicts():
        print(json.dumps(row, indent=2, ensure_ascii=False))
        print("-" * 40)


if __name__ == "__main__":
    main()
