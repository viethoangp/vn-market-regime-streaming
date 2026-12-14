"""Entity linking bằng từ điển (module A, docs/PLAN.md mục 4): tìm công ty VN100 trong tiêu đề/sapo -> mã, ngành, trọng số.

Từ điển ghép từ:
- data/raw/stock_list.csv: mã, tên pháp lý, ngành ICB cấp 1/2, VN30, ngân hàng
- labeling/aliases.json: tên thương hiệu, tên ngắn, công ty con chưa niêm yết (dùng chung với prompt silver; KHÔNG sửa file
  đó ở đây vì prompt_id của silver phụ thuộc vào nó) + mục "not" (tên dễ nhầm, dùng để chặn)
- EXTRA_ALIASES bên dưới: tên thương hiệu bổ sung chỉ dùng cho linker
- tên pháp lý bỏ phần loại hình (Công ty Cổ phần, Tập đoàn, Ngân hàng TMCP, ...) rồi ghép lại với các tiền tố hay gặp trên báo
  ("Công ty", "CTCP", "Tập đoàn", "Ngân hàng", ...). Phần lõi đứng một mình KHÔNG được dùng (nhiều lõi là cụm chung chung
  như "Nam Việt", "Quân đội"), trừ khi đã có trong alias.

So khớp:
- Văn bản chuẩn hóa Unicode NFC. Ranh giới từ theo \\w của Unicode (chữ có dấu tính là chữ).
- Mã cổ phiếu và alias ngắn viết hoa: phân biệt hoa thường. Tên dài: không phân biệt.
- Mã dễ trùng nghĩa (AMBIGUOUS_CODES, ví dụ HCM trong "TP.HCM", VND là đơn vị tiền) chỉ nhận khi có ngữ cảnh
  "mã X", "cổ phiếu X", "(X)", "X:".
- Các khớp chồng nhau: giữ khớp dài hơn ("Chứng khoán BIDV" -> BSI, không phải BID). Khớp với tên trong mục "not" thì bỏ.
- Công ty được nhắc với vai trò nguồn nhận định ("Theo SSI", "SSI Research", "VNDirect cho rằng") có kind = "source":
  không phải đối tượng của tin, nên tickers() mặc định bỏ qua (không tính sentiment cho nguồn).
Đầu ra: danh sách Mention theo thứ tự xuất hiện; tickers() trả về các mã không trùng theo thứ tự xuất hiện.

Trọng số (build_entity_table): vốn hóa = số cổ phiếu niêm yết (listedShare trên bảng giá Vietcap, chụp tại ngày chạy) × giá
đóng cửa EOD mới nhất; tỷ trọng trong VN100 và trong ngành ICB cấp 2. Số cổ phiếu là ảnh chụp hiện tại (không có lịch sử),
nên trọng số quá khứ chỉ gần đúng: ghi vào phần hạn chế. Mã thiếu listedShare thì dùng giá trị giao dịch bình quân 20 phiên.

Chạy:
    .venv/bin/python -m features.entities --build            # tạo data/processed/entities/vn100_entities.csv
    .venv/bin/python -m features.entities "Hòa Phát lãi kỷ lục, cổ phiếu HPG tăng trần"   # thử linker
"""
import argparse
import json
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache

import pandas as pd
import requests

from ingest.config import PROCESSED_DIR, RAW_DIR, ROOT

ALIASES_PATH = ROOT / "labeling" / "aliases.json"
ENTITY_TABLE = PROCESSED_DIR / "entities" / "vn100_entities.csv"
MARKET = "MARKET"

EXTRA_ALIASES = {
    "BMP": ["Nhựa Bình Minh"], "BVH": ["Bảo Việt"], "BWE": ["Biwase"], "CMG": ["CMC"], "DBC": ["Dabaco"],
    "DSE": ["DNSE"], "DXG": ["Bluemarq"], "GMD": ["Gemadept"], "HDG": ["Hà Đô"], "HT1": ["Xi măng Hà Tiên", "Vicem Hà Tiên"],
    "KOS": ["Kosy"], "NT2": ["Nhơn Trạch 2"], "PAN": ["PAN Group"], "PHR": ["Cao su Phước Hòa"],
    "REE": ["Cơ điện lạnh"], "SBT": ["Thành Thành Công - Biên Hòa", "TTC AgriS"], "SIP": ["Sài Gòn VRG"],
    "SJS": ["SJ Group"], "VGC": ["Viglacera"], "VPI": ["Văn Phú"], "VIX": ["Chứng khoán VIX"], "VTP": ["Viettel Post"],
    "VNM": ["Sữa Việt Nam"], "GAS": ["PV Gas", "PVGas"], "VHC": ["Vĩnh Hoàn"], "CTS": ["Chứng khoán Vietinbank", "VietinBank Securities"],
}
AMBIGUOUS_CODES = {"HCM", "VND"}
LEGAL_PREFIXES = [  # dài trước ngắn
    "Công ty Cổ phần - Tổng Công ty", "Công ty Tài chính Tổng hợp Cổ phần", "Ngân hàng Thương mại Cổ phần",
    "Công ty Cổ phần Tập đoàn", "Tổng Công ty Cổ phần", "Công ty Cổ phần", "Tổng Công ty", "Tập đoàn",
]
LEGAL_SUFFIXES = ["- Công ty Cổ phần", "- Công ty CP", "- CTCP"]
PREFIX_FORMS = {  # loại hình -> các cách báo hay viết trước phần lõi
    "bank": ["Ngân hàng", "Ngân hàng TMCP", "NHTMCP"],
    "group": ["Tập đoàn", "CTCP Tập đoàn", "Công ty Cổ phần Tập đoàn"],
    "corp": ["Tổng Công ty", "TCT"],
    "company": ["Công ty", "Công ty Cổ phần", "CTCP"],
}
MARKET_PATTERN = r"VN-?Index|VN30-?Index|thị trường chứng khoán|chứng khoán Việt Nam|sàn HOSE|HoSE|HOSE"
SOURCE_AFTER = re.compile(r"\s+(?:Research|cho rằng|nhận định|khuyến nghị)(?!\w)")
SOURCE_BEFORE = re.compile(r"(?:^|\W)(?:[Tt]heo|[Bb]áo cáo của|[Cc]huyên gia)\s+$")
CONTEXT_PATTERN = r"(?:(?:(?i:mã|cổ phiếu)|CP|HOSE:|HNX:)\s+{c}(?!\w)|\({c}\)|(?<!\w){c}:)"


@dataclass(frozen=True)
class Mention:
    ticker: str          # mã, hoặc MARKET
    surface: str         # đoạn văn bản khớp
    start: int
    end: int
    kind: str            # code / alias / name / market / source (công ty là nguồn nhận định: "Theo SSI", "SSI Research")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def _core(name: str) -> tuple[str, str]:
    """Tên pháp lý -> (loại hình, phần lõi)."""
    n = re.sub(r"\s+", " ", nfc(name)).strip()
    for suf in LEGAL_SUFFIXES:
        if n.lower().endswith(suf.lower()):
            n = n[: -len(suf)].strip()
    for pre in LEGAL_PREFIXES:
        if n.lower().startswith(pre.lower() + " "):
            rest = n[len(pre):].strip(" -")
            kind = ("bank" if pre.startswith("Ngân hàng") else "group" if "Tập đoàn" in pre
                    else "corp" if "Tổng Công ty" in pre else "company")
            return kind, rest
    return "company", n


def name_surfaces(name: str) -> list[str]:
    kind, core = _core(name)
    out = {nfc(name), core if core.lower().startswith(("chứng khoán", "tập đoàn")) else ""}
    for form in PREFIX_FORMS[kind] + (PREFIX_FORMS["company"] if kind != "bank" else []):
        out.add(f"{form} {core}")
    return sorted(s for s in out if s and len(s) >= 6)


def _not_surfaces(raw: dict) -> list[str]:
    out = []
    for vals in raw.get("not", {}).values():
        for v in vals:
            out += [x.strip() for x in v.split(" (")[0].split(",") if x.strip()]
    return out


class Linker:
    def __init__(self, stock_list: pd.DataFrame | None = None, aliases: dict | None = None):
        sl = stock_list if stock_list is not None else pd.read_csv(RAW_DIR / "stock_list.csv")
        raw = aliases if aliases is not None else json.loads(ALIASES_PATH.read_text(encoding="utf-8"))
        self.tickers_known = set(sl["ticker"])
        exact: dict[str, tuple[str, str]] = {}   # phân biệt hoa thường: surface -> (mã, kind)
        loose: dict[str, tuple[str, str]] = {}   # không phân biệt: surface viết thường -> (mã, kind)
        for r in sl.itertuples():
            for s in name_surfaces(r.company_name):
                loose.setdefault(s.lower(), (r.ticker, "name"))
        merged = {t: list(v) for t, v in raw.get("aliases", {}).items()}
        for t, v in EXTRA_ALIASES.items():
            merged.setdefault(t, []).extend(v)
        for t, vals in merged.items():
            if t not in self.tickers_known:
                continue
            for a in map(nfc, vals):
                # alias ngắn hoặc viết hoa toàn bộ (MB, HSC, BIDV): phân biệt hoa thường; tên dài: không phân biệt
                if a.isupper() or len(a) <= 4:
                    exact[a] = (t, "alias")
                else:
                    loose[a.lower()] = (t, "alias")
        for t in self.tickers_known - AMBIGUOUS_CODES:
            exact[t] = (t, "code")
        self.blockers = {nfc(s) for s in _not_surfaces(raw)}
        self.exact, self.loose = exact, loose
        self.re_exact = self._compile(list(exact) + list(self.blockers), 0)
        self.re_loose = self._compile(list(loose), re.IGNORECASE)
        self.re_ctx = re.compile("|".join(CONTEXT_PATTERN.format(c=c) for c in sorted(AMBIGUOUS_CODES & self.tickers_known)))
        self.re_market = re.compile(rf"(?<!\w)(?:{MARKET_PATTERN})(?!\w)")

    @staticmethod
    def _compile(surfaces: list[str], flags: int) -> re.Pattern:
        alts = "|".join(re.escape(s) for s in sorted(set(surfaces), key=len, reverse=True))
        return re.compile(rf"(?<!\w)(?:{alts})(?!\w)", flags)

    def link(self, text: str | None, with_market: bool = True) -> list[Mention]:
        if not text:
            return []
        text = nfc(text)
        cands: list[Mention] = []
        for m in self.re_exact.finditer(text):
            s = m.group(0)
            t, kind = ("", "blocked") if s in self.blockers else self.exact[s]
            cands.append(Mention(t, s, m.start(), m.end(), kind))
        for m in self.re_loose.finditer(text):
            t, kind = self.loose[m.group(0).lower()]
            cands.append(Mention(t, m.group(0), m.start(), m.end(), kind))
        for m in self.re_ctx.finditer(text):
            code = next(c for c in AMBIGUOUS_CODES if c in m.group(0))
            i = m.start() + m.group(0).index(code)
            cands.append(Mention(code, code, i, i + len(code), "code"))
        if with_market:
            cands += [Mention(MARKET, m.group(0), m.start(), m.end(), "market") for m in self.re_market.finditer(text)]
        # chồng nhau: giữ khớp dài hơn, rồi khớp đứng trước
        chosen: list[Mention] = []
        for c in sorted(cands, key=lambda c: (-(c.end - c.start), c.start)):
            if all(c.end <= o.start or c.start >= o.end for o in chosen):
                chosen.append(c)
        out = []
        for c in sorted((c for c in chosen if c.ticker), key=lambda c: c.start):
            if c.ticker != MARKET and (SOURCE_AFTER.match(text, c.end) or SOURCE_BEFORE.search(text[max(0, c.start - 20):c.start])):
                c = Mention(c.ticker, c.surface, c.start, c.end, "source")
            out.append(c)
        return out

    def tickers(self, text: str | None, with_market: bool = False, with_sources: bool = False) -> list[str]:
        """Các mã được nhắc tới (không trùng, theo thứ tự). Mặc định bỏ lần nhắc chỉ với vai trò nguồn nhận định."""
        out: list[str] = []
        for m in self.link(text, with_market=with_market):
            if (with_sources or m.kind != "source") and m.ticker not in out:
                out.append(m.ticker)
        return out


@lru_cache(maxsize=1)
def default_linker() -> Linker:
    return Linker()


# ---------------------------------------------------------------- bảng entity + trọng số

def fetch_listed_shares(tickers: list[str]) -> tuple[dict[str, float], list]:
    """Số cổ phiếu niêm yết từ bảng giá Vietcap (một lần gọi cho cả rổ). Trả về (mã -> số cổ phiếu, phản hồi thô)."""
    from ingest import vci  # tránh phụ thuộc mạng khi chỉ dùng linker
    r = requests.post(vci.BASE + "/price/symbols/getList", headers=vci.HEADERS, json={"symbols": tickers}, timeout=30)
    r.raise_for_status()
    data = r.json()
    out = {}
    for x in data:
        info = x.get("listingInfo") or {}
        if info.get("symbol") and info.get("listedShare"):
            out[info["symbol"]] = float(info["listedShare"])
    return out, data


def build_entity_table() -> pd.DataFrame:
    sl = pd.read_csv(RAW_DIR / "stock_list.csv")
    eod = pd.read_parquet(PROCESSED_DIR / "eod" / "eod.parquet")
    last = eod[eod["ticker"].isin(sl["ticker"])].sort_values("date").groupby("ticker").tail(20)
    close = last.groupby("ticker")["close"].last()
    adv20 = last.groupby("ticker")["value"].mean()
    shares, raw = fetch_listed_shares(sorted(sl["ticker"]))
    stamp = datetime.now(timezone.utc)
    raw_path = RAW_DIR / "reference" / f"vietcap_listing_info_{stamp:%Y%m%dT%H%M%SZ}.json"  # mỗi lần một file, không ghi đè
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(json.dumps([{"listingInfo": x.get("listingInfo")} for x in raw], ensure_ascii=False))

    df = sl[["ticker", "company_name", "exchange", "industry_l1", "industry_l2", "is_vn30", "is_bank"]].copy()
    df["close"] = df["ticker"].map(close)
    df["listed_shares"] = df["ticker"].map(shares)
    df["market_cap"] = df["listed_shares"] * df["close"]
    df["adv20"] = df["ticker"].map(adv20)
    df["weight_source"] = df["market_cap"].notna().map({True: "market_cap", False: "adv20"})
    size = df["market_cap"].where(df["market_cap"].notna(), df["adv20"])
    # mã thiếu vốn hóa: quy adv20 về cùng thang bằng tỷ lệ vốn hóa/adv20 trung vị
    ratio = (df["market_cap"] / df["adv20"]).median()
    size = size.where(df["weight_source"] == "market_cap", df["adv20"] * ratio)
    df["weight_vn100"] = size / size.sum()
    df["weight_in_industry"] = size / size.groupby(df["industry_l2"]).transform("sum")
    df["as_of"] = stamp.date().isoformat()
    df["close_date"] = eod["date"].max().date().isoformat()
    df["listing_source"] = raw_path.name
    ENTITY_TABLE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(ENTITY_TABLE, index=False)
    return df


def load_entity_table() -> pd.DataFrame:
    return pd.read_csv(ENTITY_TABLE)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("text", nargs="*", help="văn bản để thử linker")
    ap.add_argument("--build", action="store_true", help="tạo bảng entity + trọng số")
    args = ap.parse_args()
    if args.build:
        df = build_entity_table()
        print(df.sort_values("weight_vn100", ascending=False)[
            ["ticker", "industry_l2", "market_cap", "weight_vn100", "weight_in_industry", "weight_source"]].head(15).to_string(index=False))
        print(f"{len(df)} mã, thiếu vốn hóa: {(df['weight_source'] != 'market_cap').sum()} -> {ENTITY_TABLE}")
    if args.text:
        for m in default_linker().link(" ".join(args.text)):
            print(m)


if __name__ == "__main__":
    main()
