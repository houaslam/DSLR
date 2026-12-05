import sys
import csv
import shutil


def log_error(msg):
    print(msg, file=sys.stderr)
    sys.exit(1)


# no len/sum/min/max/sorted allowed for the stats, so everything is done by hand

def count(values):
    n = 0
    for _ in values:
        n += 1
    return n


def mean(values):
    total = 0.0
    for v in values:
        total += v
    return total / count(values)


def variance(values):
    # sample variance (divide by n - 1), same as pandas
    m = mean(values)
    total = 0.0
    for v in values:
        total += (v - m) ** 2
    return total / (count(values) - 1)


def std(values):
    # std is just the square root of the variance
    return variance(values) ** 0.5


def skewness(values):
    # does the distribution lean to one side?
    # 0 = symmetric, > 0 = long tail on the right, < 0 = long tail on the left
    # cubing keeps the sign, so values far on one side push it that way
    n = count(values)
    m = mean(values)
    m2 = 0.0
    m3 = 0.0
    for v in values:
        m2 += (v - m) ** 2
        m3 += (v - m) ** 3
    m2 /= n
    m3 /= n
    if m2 == 0:
        return 0.0
    # last part is the small-sample correction pandas uses
    return (m3 / m2 ** 1.5) * ((n * (n - 1)) ** 0.5 / (n - 2))


def minimum(values):
    res = values[0]
    for v in values:
        if v < res:
            res = v
    return res


def maximum(values):
    res = values[0]
    for v in values:
        if v > res:
            res = v
    return res


def merge(left, right):
    res = []
    i = 0
    j = 0
    while i < count(left) and j < count(right):
        if left[i] <= right[j]:
            res.append(left[i])
            i += 1
        else:
            res.append(right[j])
            j += 1
    res.extend(left[i:])
    res.extend(right[j:])
    return res


def merge_sort(values):
    n = count(values)
    if n <= 1:
        return values
    mid = n // 2
    return merge(merge_sort(values[:mid]), merge_sort(values[mid:]))


def percentile(sorted_values, p):
    # linear interpolation between the two closest values (same as pandas)
    pos = p * (count(sorted_values) - 1)
    low = int(pos)
    frac = pos - low
    if frac == 0:
        return sorted_values[low]
    return sorted_values[low] + frac * (sorted_values[low + 1] - sorted_values[low])


def describe_feature(values, n_rows):
    s = merge_sort(values)
    n = count(values)
    nan = float("nan")
    stats = {
        "Count": n,
        "Mean": mean(values),
        "Std": std(values) if n > 1 else nan,
        "Min": minimum(values),
        "25%": percentile(s, 0.25),
        "50%": percentile(s, 0.5),
        "75%": percentile(s, 0.75),
        "Max": maximum(values),
    }
    # bonus fields
    stats["Missing"] = n_rows - n
    stats["Range"] = stats["Max"] - stats["Min"]
    stats["Variance"] = variance(values) if n > 1 else nan
    stats["IQR"] = stats["75%"] - stats["25%"]
    stats["Skewness"] = skewness(values) if n > 2 else nan
    return stats


def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def read_numeric_features(path):
    # returns ({feature: [values]}, number of rows), empty cells skipped
    n_rows = 0
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ValueError("empty file")
        data = {name: [] for name in header}
        numeric = {name: True for name in header}
        for line, row in enumerate(reader, start=2):
            if count(row) != count(header):
                raise ValueError(f"wrong number of fields on line {line}")
            n_rows += 1
            for name, cell in zip(header, row):
                cell = cell.strip()
                if cell == "":
                    continue
                if numeric[name] and is_number(cell):
                    data[name].append(float(cell))
                else:
                    numeric[name] = False
    # Index is just the row number, not a feature
    features = {
        name: data[name]
        for name in header
        if numeric[name] and count(data[name]) > 0 and name != "Index"
    }
    return features, n_rows


ROWS = ["Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max",
        "Missing", "Range", "Variance", "IQR", "Skewness"]
LABEL = 9


def print_stats(stats):
    names = list(stats)
    widths = {}
    for name in names:
        widths[name] = (count(name) if count(name) > 14 else 14) + 2
    term_width = shutil.get_terminal_size((160, 24)).columns

    # split the columns in blocks so the table fits in the terminal
    blocks = [[]]
    used = LABEL
    for name in names:
        if blocks[-1] and used + widths[name] > term_width:
            blocks.append([])
            used = LABEL
        blocks[-1].append(name)
        used += widths[name]

    for i, block in enumerate(blocks):
        if i > 0:
            print()
        line = " " * LABEL
        for name in block:
            line += f"{name:>{widths[name]}}"
        print(line)
        for row in ROWS:
            line = f"{row:<{LABEL}}"
            for name in block:
                line += f"{stats[name][row]:>{widths[name]}.6f}"
            print(line)


def main():
    if count(sys.argv) != 2:
        log_error("usage: python describe.py <dataset.csv>")
    path = sys.argv[1]
    try:
        features, n_rows = read_numeric_features(path)
    except FileNotFoundError:
        log_error(f"File not found: {path}")
    except IsADirectoryError:
        log_error(f"{path} is a directory")
    except PermissionError:
        log_error(f"Permission denied: {path}")
    except (UnicodeDecodeError, csv.Error, ValueError) as e:
        log_error(f"Can't read {path}: {e}")

    if not features:
        log_error("No numeric feature in the dataset")

    stats = {}
    for name, values in features.items():
        stats[name] = describe_feature(values, n_rows)
    print_stats(stats)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
