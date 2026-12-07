import argparse
import os
import re
import sys
from urllib.parse import unquote, urlparse

import gdown
import requests
from tqdm import tqdm


def extract_gdrive_id(url: str) -> str:
    """Extracts the file ID from a Google Drive URL, supporting view and uc links."""
    match = re.search(r"/file/d/([a-zA-Z0-9_-]+)", url)
    if match:
        return match.group(1)
    match = re.search(r"[?&]id=([a-zA-Z0-9_-]+)", url)
    if match:
        return match.group(1)
    return None


def format_dropbox_url(url: str) -> str:
    """Ensures a Dropbox URL is formatted for direct download and fixes schema typos."""
    # Fix accidental 'ttps://' typo from copy-pasting
    if url.startswith("ttps://"):
        url = "h" + url
    elif not url.startswith("http"):
        url = "https://" + url

    if "dropbox.com" in url.lower():
        print("Detected Dropbox Link. Optimizing for direct download...")
        if "dl=0" in url:
            url = url.replace("dl=0", "dl=1")
        elif "dl=1" not in url:
            url += "&dl=1" if "?" in url else "?dl=1"

    return url


def get_filename_from_url(url: str, response: requests.Response) -> str:
    """Extract filename from Content-Disposition header or fallback to URL path."""
    content_disp = response.headers.get("Content-Disposition")
    if content_disp and "filename=" in content_disp:
        parts = content_disp.split("filename=")
        filename = parts[-1].split(";")[0].strip("\"' ")
        if filename:
            if filename.lower().startswith("utf-8''"):
                filename = filename[7:]
            return unquote(filename)

    parsed_url = urlparse(url)
    filename = os.path.basename(parsed_url.path)
    if not filename or filename == "/" or filename.lower() == "uc":
        filename = "downloaded_file"
    return unquote(filename)


def download_file(
    url: str, output_dir: str = ".", custom_name: str = None, min_size_mb: float = 5.0
) -> bool:
    """Download a file with dynamic progress tracking, GDrive, and Dropbox support."""
    min_size_bytes = int(min_size_mb * 1024 * 1024)
    os.makedirs(output_dir, exist_ok=True)

    # 1. Format URL for Dropbox and schema typos
    url = format_dropbox_url(url)

    # 2. Check for Google Drive
    gdrive_id = extract_gdrive_id(url)

    if gdrive_id:
        print(f"Detected Google Drive Link. File ID: {gdrive_id}")
        clean_url = f"https://drive.google.com/uc?id={gdrive_id}"

        if custom_name:
            file_path = os.path.join(output_dir, custom_name)
        else:
            try:
                filename = gdown.extract_filename(clean_url)
                if not filename:
                    filename = f"gdrive_{gdrive_id}"
            except Exception:
                filename = f"gdrive_{gdrive_id}"
            file_path = os.path.join(output_dir, filename)

        print(f"Downloading through gdown to: {file_path}")
        try:
            output = gdown.download(clean_url, file_path, quiet=False, fuzzy=True)
            if not output:
                return False

            downloaded_bytes = os.path.getsize(file_path)
            if downloaded_bytes < min_size_bytes:
                if os.path.exists(file_path):
                    os.remove(file_path)
                raise ValueError(
                    f"Downloaded file size ({downloaded_bytes / (1024 * 1024):.2f} MB) "
                    f"is less than required minimum ({min_size_mb} MB)."
                )
            print(f"✅ Success: Downloaded {downloaded_bytes / (1024 * 1024):.2f} MB\n")
            return True
        except Exception as e:
            print(f"❌ Error downloading from Google Drive: {e}\n", file=sys.stderr)
            if os.path.exists(file_path):
                os.remove(file_path)
            return False

    else:
        # Standard & Dropbox URL Downloader Flow
        file_path = None
        session = requests.Session()
        try:
            # Extended timeout for Dropbox as generating large zips can take a few seconds
            response = session.get(url, stream=True, timeout=60)
            response.raise_for_status()

            content_type = response.headers.get("Content-Type", "")
            if "text/html" in content_type.lower():
                print(
                    "❌ Error: Target link returned an HTML page instead of raw file content.",
                    file=sys.stderr,
                )
                return False

            filename = (
                custom_name if custom_name else get_filename_from_url(url, response)
            )
            file_path = os.path.join(output_dir, filename)

            content_length = response.headers.get("content-length")
            total_size = int(content_length) if content_length else 0

            print(f"Downloading: {url}")
            print(f"Saving to: {file_path}")

            block_size = 1024 * 1024
            downloaded_bytes = 0

            with (
                open(file_path, "wb") as f,
                tqdm(
                    total=total_size if total_size > 0 else None,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=filename,
                    ncols=80,
                ) as bar,
            ):
                for chunk in response.iter_content(chunk_size=block_size):
                    if chunk:
                        f.write(chunk)
                        chunk_len = len(chunk)
                        downloaded_bytes += chunk_len
                        bar.update(chunk_len)

            if downloaded_bytes < min_size_bytes:
                if os.path.exists(file_path):
                    os.remove(file_path)
                raise ValueError(
                    f"Downloaded file size ({downloaded_bytes / (1024 * 1024):.2f} MB) "
                    f"is less than required minimum ({min_size_mb} MB)."
                )

            print(f"✅ Success: Downloaded {downloaded_bytes / (1024 * 1024):.2f} MB\n")
            return True

        except Exception as e:
            print(f"❌ Error downloading {url}: {e}\n", file=sys.stderr)
            if file_path and os.path.exists(file_path):
                os.remove(file_path)
            return False


def main():
    parser = argparse.ArgumentParser(
        description="Download large files with progress bar and GDrive/Dropbox support."
    )
    parser.add_argument(
        "urls", nargs="+", type=str, help="One or more file download URLs."
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=str,
        default=".",
        help="Directory to save downloaded files.",
    )
    parser.add_argument(
        "-n",
        "--names",
        nargs="*",
        type=str,
        default=[],
        help="Optional custom filenames corresponding in order to the URLs.",
    )
    parser.add_argument(
        "-m",
        "--min-size",
        type=float,
        default=5.0,
        help="Minimum file size in MB required.",
    )

    args = parser.parse_args()

    # Validate names length matches URLs if names are provided
    if args.names and len(args.names) != len(args.urls):
        print(
            f"❌ Error: Provided {len(args.names)} names for {len(args.urls)} URLs. The number of names must match the number of URLs.",
            file=sys.stderr,
        )
        sys.exit(1)

    all_successful = True

    for i, url in enumerate(args.urls):
        custom_name = args.names[i] if args.names else None
        success = download_file(
            url=url,
            output_dir=args.output_dir,
            custom_name=custom_name,
            min_size_mb=args.min_size,
        )
        if not success:
            all_successful = False

    if not all_successful:
        sys.exit(1)


if __name__ == "__main__":
    main()
