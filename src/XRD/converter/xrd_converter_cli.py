import argparse
import os
import sys

try:
    from xrd_converter_core import list_xrd_files, process_xrd_data
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from xrd_converter_core import list_xrd_files, process_xrd_data


def batch_process_xrd(input_folder):
    """Find and batch-process all .csv and .xrdml files in a folder."""
    if not os.path.isdir(input_folder):
        print(f"Error: Directory '{input_folder}' does not exist.")
        return

    output_folder = os.path.join(input_folder, "processed_xrd_data")
    os.makedirs(output_folder, exist_ok=True)

    xrd_files = list_xrd_files(input_folder)
    if not xrd_files:
        print(f"No matchable .csv or .xrdml files found in '{input_folder}'.")
        return

    print(f"Found {len(xrd_files)} datasets. Batch conversion started...\n")

    success_count = 0
    for file_path in xrd_files:
        filename = os.path.basename(file_path)
        base_name = os.path.splitext(filename)[0]
        output_path = os.path.join(output_folder, f"clean_{base_name}.csv")

        success, err_msg = process_xrd_data(file_path, output_path)
        if success:
            print(f"  -> Successfully Processed: {filename} -> processed_xrd_data/clean_{base_name}.csv")
            success_count += 1
        else:
            print(f"  -> Failed Processing {filename}: {err_msg}")

    print(f"\nBatch processing complete! Cleaned {success_count}/{len(xrd_files)} files.")


def main():
    parser = argparse.ArgumentParser(
        description="Convert custom XRD CSV or native XML XRDML datasets into plotting-ready formats."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('-f', '--file', type=str, help="Path to a single .csv or .xrdml file.")
    group.add_argument('-b', '--batch', type=str, help="Path to a folder containing files for batch processing.")
    args = parser.parse_args()

    if args.file:
        if not os.path.isfile(args.file):
            print(f"Error: The target path '{args.file}' is invalid.")
            sys.exit(1)

        dir_name = os.path.dirname(args.file)
        base_name = os.path.splitext(os.path.basename(args.file))[0]
        output_file = os.path.join(dir_name, f"clean_{base_name}.csv") if dir_name else f"clean_{base_name}.csv"

        print(f"Processing: {args.file}")
        success, err_msg = process_xrd_data(args.file, output_file)
        if success:
            print(f"Success! Saved as: {output_file}")
        else:
            print(f"Failure: {err_msg}")

    elif args.batch:
        batch_process_xrd(args.batch)


if __name__ == "__main__":
    main()
