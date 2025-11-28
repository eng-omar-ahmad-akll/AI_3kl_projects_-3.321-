from collections import Counter

def min_deletions_to_balance(arr):
    freq = Counter(arr)  # count frequency of each element
    deletions = 0
    for x, count in freq.items():
        if x == 0:
            deletions += count  # all zeros must be deleted
        elif count > x:
            deletions += count - x  # delete extra occurrences
        elif count < x:
            deletions += count  # delete all, cannot be balanced
    return deletions

def main():
    t = int(input("Enter number of test cases: "))
    for _ in range(t):
        n = int(input("Enter the size of the array: "))
        arr = list(map(int, input("Enter the array elements: ").split()))
        print(min_deletions_to_balance(arr))

if __name__ == "__main__":
    main()
