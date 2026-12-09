import argparse
from obc_lt.data.acquire import extract_deciphered

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--archive', default='data/raw/HUST-OBC.zip')
    p.add_argument('--destination', default='data/raw/HUST-OBC')
    a = p.parse_args()
    print(extract_deciphered(a.archive, a.destination))
