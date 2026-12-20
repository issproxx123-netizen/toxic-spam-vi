import os
import time
import pandas as pd
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# ===== CẤU HÌNH =====
API_KEY = os.environ.get("YOUTUBE_API_KEY", "API_KEY_CỦA_TÔI")
VIDEO_IDS = ["r1rmnvgJcI4", "TUVipEntCMM"]
MAX_PER_VIDEO = 1000
OUTPUT = "data/raw/youtube_comments.csv"
# ====================

if API_KEY == "API_KEY_CỦA_TÔI":
    raise SystemExit("Chưa đặt YOUTUBE_API_KEY (biến môi trường hoặc sửa biến API_KEY trong file).")

youtube = build("youtube", "v3", developerKey=API_KEY)

rows = []
for vid in VIDEO_IDS:
    token, count, skipped = None, 0, 0
    print(f"Đang lấy bình luận video {vid}...")
    try:
        # Lấy mã kênh của chủ video để loại bình luận của chủ kênh (kể cả bình luận ghim)
        info = youtube.videos().list(part="snippet", id=vid).execute()
        if not info["items"]:
            print("  Không tìm thấy video, bỏ qua.")
            continue
        owner_channel = info["items"][0]["snippet"]["channelId"]

        while count < MAX_PER_VIDEO:
            res = youtube.commentThreads().list(
                part="snippet",
                videoId=vid,
                maxResults=100,
                pageToken=token,
                textFormat="plainText",
            ).execute()

            for it in res["items"]:
                s = it["snippet"]["topLevelComment"]["snippet"]
                author = s.get("authorChannelId", {}).get("value")
                if author == owner_channel:
                    skipped += 1
                    continue
                rows.append({
                    "source": "youtube",
                    "video_id": vid,
                    "comment": s["textDisplay"],
                    "likes": s["likeCount"],
                    "published": s["publishedAt"],
                })
                count += 1

            token = res.get("nextPageToken")
            if not token:
                break
            time.sleep(0.5)
    except HttpError as e:
        print(f"Lỗi video {vid}: {e}")
        continue
    print(f"  -> {count} bình luận (đã bỏ {skipped} bình luận của chủ kênh)")

df = pd.DataFrame(rows)
if df.empty:
    print("Không lấy được bình luận nào.")
else:
    df = df.drop_duplicates(subset="comment")
    df = df[df["comment"].str.split().str.len() >= 3]
    os.makedirs("data/raw", exist_ok=True)
    df.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print("Đã lưu:", OUTPUT, df.shape)
    print(df.head())