import re
import sys

SECTION = re.compile(r'^(FAIL|ERROR): (.+?)\n-{70}\n(.*?)(?=^={70}$|^-{70}$)', re.S | re.M)


def failure_lines(log: str) -> list:
    lines = []
    for kind, test, traceback in SECTION.findall(log):
        last_line = [line for line in traceback.strip().splitlines() if line.strip()][-1]
        lines.append(f'::error title={kind} {test[:150]}::{last_line[:400]}')
    return lines


if __name__ == '__main__':
    print('\n'.join(failure_lines(open(sys.argv[1], encoding='utf-8').read())))
