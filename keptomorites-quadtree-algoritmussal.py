import math
import time
import os
import csv
import struct
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import networkx as nx
from skimage.metrics import structural_similarity


# ============================================================
# BEÁLLÍTÁSOK
# ============================================================
# A dolgozatban használt három tesztkép fájlneve.
TEST_IMAGES = [
    "zoldes.jpg",
    "padlo.jpg",
    "napraforgo.jpg",
]

# A Quadtree rögzített referencia-összehasonlításához használt paraméterei.
QUADTREE_THRESHOLD = 1000
QUADTREE_MAX_DEPTH = 8

# Automatikus Quadtree-paraméterkeresés.
# A program minden threshold × max_depth kombinációt kipróbál.
QUADTREE_THRESHOLD_VALUES = [5, 10, 20, 50, 100, 150, 250, 500, 1000]
QUADTREE_MAX_DEPTH_VALUES = [4, 6, 8, 10]

# A végső automatikus választás elsődleges minőségi célja.
# A program először azokat a konfigurációkat keresi, amelyek legalább ezt
# az SSIM-értéket elérik, és közülük a legkisebb fájlt választja.
TARGET_SSIM = 0.95

# JPEG összehasonlítási minőség (0-100).
JPEG_QUALITY = 85

# Eredménykönyvtár.
OUTPUT_DIR = "compression_comparison"

# Ha True, a Quadtree eredményét és fáját is megjeleníti.
# A mérésekhez nem szükséges, ezért tömeges futtatásnál False ajánlott.
SHOW_VISUALS = False


# ============================================================
# QUADTREE CSOMÓPONT
# ============================================================
# Egy csomópont egy képrégiót reprezentál.
# Színes kép esetén a value nem egyetlen szám,
# hanem egy RGB vektor: [R, G, B].
class QuadtreeNode:
    def __init__(self, x, y, width, height, value, variance, depth, is_leaf=True):
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.value = value
        self.variance = variance
        self.depth = depth
        self.is_leaf = is_leaf
        self.children = []


# ============================================================
# KÉP BETÖLTÉSE
# ============================================================
def load_image_color(path):
    """RGB képet tölt be float32 NumPy tömbként."""
    with Image.open(path) as img:
        return np.array(img.convert("RGB"), dtype=np.float32)


# ============================================================
# RÉGIÓ STATISZTIKÁK
# ============================================================
def region_stats(image, x, y, width, height):
    region = image[y:y + height, x:x + width]

    mean_val = np.mean(region, axis=(0, 1))
    variance_rgb = np.var(region, axis=(0, 1))

    # A három RGB-csatorna varianciájának átlaga.
    total_variance = float(np.mean(variance_rgb))

    return mean_val, total_variance


# ============================================================
# QUADTREE ÉPÍTÉSE
# ============================================================
def build_quadtree(image, x, y, width, height, threshold, max_depth, depth=0):
    mean_val, variance = region_stats(image, x, y, width, height)

    # Megállási feltételek:
    # - eléri a maximális mélységet;
    # - 1 pixeles a blokk;
    # - a blokk varianciája <= threshold, tehát elég homogén.
    if depth >= max_depth or width <= 1 or height <= 1 or variance <= threshold:
        return QuadtreeNode(
            x=x,
            y=y,
            width=width,
            height=height,
            value=mean_val,
            variance=variance,
            depth=depth,
            is_leaf=True,
        )

    node = QuadtreeNode(
        x=x,
        y=y,
        width=width,
        height=height,
        value=mean_val,
        variance=variance,
        depth=depth,
        is_leaf=False,
    )

    half_w = width // 2
    half_h = height // 2

    if half_w == 0 or half_h == 0:
        node.is_leaf = True
        return node

    top_left = build_quadtree(
        image, x, y, half_w, half_h, threshold, max_depth, depth + 1
    )
    top_right = build_quadtree(
        image, x + half_w, y, width - half_w, half_h,
        threshold, max_depth, depth + 1
    )
    bottom_left = build_quadtree(
        image, x, y + half_h, half_w, height - half_h,
        threshold, max_depth, depth + 1
    )
    bottom_right = build_quadtree(
        image, x + half_w, y + half_h,
        width - half_w, height - half_h,
        threshold, max_depth, depth + 1
    )

    node.children = [top_left, top_right, bottom_left, bottom_right]
    return node


# ============================================================
# QUADTREE REKONSTRUKCIÓ
# ============================================================
def reconstruct_image(node, output):
    if node.is_leaf:
        output[
            node.y:node.y + node.height,
            node.x:node.x + node.width,
        ] = node.value
    else:
        for child in node.children:
            reconstruct_image(child, output)


def reconstruct_until_depth(node, output, max_draw_depth):
    if node.is_leaf or node.depth >= max_draw_depth:
        output[
            node.y:node.y + node.height,
            node.x:node.x + node.width,
        ] = node.value
    else:
        for child in node.children:
            reconstruct_until_depth(child, output, max_draw_depth)


# ============================================================
# QUADTREE SEGÉDFÜGGVÉNYEK
# ============================================================
def count_leaves(node):
    if node.is_leaf:
        return 1
    return sum(count_leaves(child) for child in node.children)


def tree_depth(node):
    if node.is_leaf:
        return node.depth
    return max(tree_depth(child) for child in node.children)


def collect_leaf_nodes(node, leaves=None):
    if leaves is None:
        leaves = []

    if node.is_leaf:
        leaves.append(node)
    else:
        for child in node.children:
            collect_leaf_nodes(child, leaves)

    return leaves


def collect_nodes_until_depth(node, max_draw_depth, nodes=None):
    if nodes is None:
        nodes = []

    if node.is_leaf or node.depth >= max_draw_depth:
        nodes.append(node)
    else:
        for child in node.children:
            collect_nodes_until_depth(child, max_draw_depth, nodes)

    return nodes


# ============================================================
# MINŐSÉGI MÉRŐSZÁMOK: MSE, PSNR, SSIM
# ============================================================
def mse(original, compressed):
    original = original.astype(np.float64)
    compressed = compressed.astype(np.float64)
    return float(np.mean((original - compressed) ** 2))


def psnr(original, compressed):
    error = mse(original, compressed)
    if error == 0:
        return float("inf")
    return 20 * math.log10(255.0 / math.sqrt(error))


def ssim(original, compressed):
    """SSIM érték RGB képekre. 1.0 = azonos kép."""
    original_uint8 = np.clip(original, 0, 255).astype(np.uint8)
    compressed_uint8 = np.clip(compressed, 0, 255).astype(np.uint8)

    return float(
        structural_similarity(
            original_uint8,
            compressed_uint8,
            channel_axis=2,
            data_range=255,
        )
    )


# ============================================================
# TÉNYLEGES MÉRET ÉS TÖMÖRÍTÉSI TÉNYEZŐ
# ============================================================
def raw_rgb_size_bytes(image):
    """A nyers RGB-adatmennyiség: szélesség * magasság * 3 byte."""
    height, width, channels = image.shape
    return int(height * width * channels)


def file_size_bytes(path):
    return os.path.getsize(path)


def compression_factor(raw_size, compressed_size):
    """
    Tömörítési tényező = nyers RGB méret / tömörített fájl mérete.
    1-nél nagyobb érték jelent méretcsökkenést a nyers RGB-hez képest.
    """
    if compressed_size == 0:
        return float("inf")
    return raw_size / compressed_size


# ============================================================
# KOMPAKT, FA-ALAPÚ QUADTREE BINÁRIS FORMÁTUM
# ============================================================
# A fájl a fa szerkezetét preorder bejárási sorrendben tárolja.
# Nem tárolunk minden levélnél x, y, width, height adatokat, mert
# ezeket a dekóder a fa szerkezetéből és a kép méretéből újraszámolja.
#
# Fejléc:
#   4 byte  magic = b"QT02"
#   4 byte  width
#   4 byte  height
#
# Csomópontonként:
#   1 byte marker
#       0 = belső csomópont, ezt rekurzívan 4 gyermek követi
#       1 = levélcsomópont, ezt 3 byte RGB követi
#
# Levél tehát 4 byte-ot igényel (1 marker + 3 RGB), belső csomópont 1 byte-ot.
# Ez továbbra is saját, kísérleti formátum, nem szabványos képfájlformátum.
QUADTREE_MAGIC = b"QT02"
QUADTREE_HEADER_FORMAT = "<4sII"
QUADTREE_NODE_INTERNAL = 0
QUADTREE_NODE_LEAF = 1


def _write_quadtree_node(file, node):
    """Egy Quadtree-részfát ír ki preorder sorrendben."""
    if node.is_leaf:
        rgb = np.clip(np.rint(node.value), 0, 255).astype(np.uint8)
        file.write(
            struct.pack(
                "<B3B",
                QUADTREE_NODE_LEAF,
                int(rgb[0]),
                int(rgb[1]),
                int(rgb[2]),
            )
        )
        return

    file.write(struct.pack("<B", QUADTREE_NODE_INTERNAL))
    for child in node.children:
        _write_quadtree_node(file, child)


def save_quadtree_binary(root, original_shape, path):
    height, width, _ = original_shape

    with open(path, "wb") as file:
        file.write(
            struct.pack(
                QUADTREE_HEADER_FORMAT,
                QUADTREE_MAGIC,
                width,
                height,
            )
        )
        _write_quadtree_node(file, root)


def _read_exact(file, size, error_message):
    data = file.read(size)
    if len(data) != size:
        raise ValueError(error_message)
    return data


def _decode_quadtree_node(file, output, x, y, width, height):
    """Egy részfát olvas vissza, a régió geometriáját rekurzívan számolva."""
    marker = struct.unpack(
        "<B",
        _read_exact(file, 1, "Hiányos Quadtree csomópontadat."),
    )[0]

    if marker == QUADTREE_NODE_LEAF:
        r, g, b = struct.unpack(
            "<3B",
            _read_exact(file, 3, "Hiányos Quadtree RGB-adat."),
        )
        output[y:y + height, x:x + width] = [r, g, b]
        return

    if marker != QUADTREE_NODE_INTERNAL:
        raise ValueError("Ismeretlen Quadtree csomópontjelző.")

    if width <= 1 or height <= 1:
        raise ValueError("Hibás Quadtree: nem osztható régió belső csomópontként szerepel.")

    half_w = width // 2
    half_h = height // 2

    # Ugyanaz a gyermeksorrend és felosztás, mint a build_quadtree() függvényben.
    _decode_quadtree_node(file, output, x, y, half_w, half_h)
    _decode_quadtree_node(file, output, x + half_w, y, width - half_w, half_h)
    _decode_quadtree_node(file, output, x, y + half_h, half_w, height - half_h)
    _decode_quadtree_node(
        file, output, x + half_w, y + half_h, width - half_w, height - half_h
    )


def load_quadtree_binary(path):
    """A kompakt saját Quadtree-fájlból rekonstruálja az RGB képet."""
    header_size = struct.calcsize(QUADTREE_HEADER_FORMAT)

    with open(path, "rb") as file:
        header = _read_exact(file, header_size, "Hibás vagy hiányos Quadtree fájlfejléc.")
        magic, width, height = struct.unpack(QUADTREE_HEADER_FORMAT, header)

        if magic != QUADTREE_MAGIC:
            raise ValueError("Nem támogatott Quadtree fájlformátum.")

        output = np.zeros((height, width, 3), dtype=np.uint8)
        _decode_quadtree_node(file, output, 0, 0, width, height)

        # A fájlban pontosan egy teljes fának kell lennie.
        if file.read(1) != b"":
            raise ValueError("A Quadtree fájl végén váratlan többletadat található.")

    return output


# ============================================================
# JPEG / PNG KÓDOLÁS ÉS DEKÓDOLÁS
# ============================================================
def array_to_pil(image):
    clipped = np.clip(image, 0, 255).astype(np.uint8)
    return Image.fromarray(clipped, mode="RGB")


def encode_jpeg(image, path, quality=85):
    start = time.perf_counter()
    array_to_pil(image).save(path, format="JPEG", quality=quality)
    return time.perf_counter() - start


def encode_png(image, path):
    start = time.perf_counter()
    array_to_pil(image).save(path, format="PNG")
    return time.perf_counter() - start


def decode_standard_image(path):
    start = time.perf_counter()
    with Image.open(path) as img:
        decoded = np.array(img.convert("RGB"), dtype=np.uint8)
    elapsed = time.perf_counter() - start
    return decoded, elapsed


# ============================================================
# EGY MÓDSZER EREDMÉNYREKORDJA
# ============================================================
def build_result_record(
    image_name,
    method,
    parameters,
    original,
    decoded,
    compressed_path,
    encoding_time,
    decoding_time,
    leaf_count=None,
    max_tree_depth=None,
):
    raw_size = raw_rgb_size_bytes(original)
    compressed_size = file_size_bytes(compressed_path)

    return {
        "image": image_name,
        "method": method,
        "parameters": parameters,
        "raw_rgb_bytes": raw_size,
        "file_size_bytes": compressed_size,
        "file_size_kb": compressed_size / 1024.0,
        "compression_factor": compression_factor(raw_size, compressed_size),
        "mse": mse(original, decoded),
        "psnr_db": psnr(original, decoded),
        "ssim": ssim(original, decoded),
        "encoding_time_s": encoding_time,
        "decoding_time_s": decoding_time,
        "leaf_count": leaf_count if leaf_count is not None else "",
        "tree_depth": max_tree_depth if max_tree_depth is not None else "",
    }


# ============================================================
# QUADTREE / JPEG / PNG ÖSSZEHASONLÍTÁS EGY KÉPEN
# ============================================================
def compare_compression_methods(
    image_path,
    threshold,
    max_depth,
    jpeg_quality,
    output_root=OUTPUT_DIR,
):
    original = load_image_color(image_path)
    image_name = os.path.basename(image_path)
    image_stem = os.path.splitext(image_name)[0]

    image_output_dir = os.path.join(output_root, image_stem)
    os.makedirs(image_output_dir, exist_ok=True)

    results = []

    # --------------------------------------------------------
    # 1) QUADTREE
    # Encoding = fa felépítése + saját bináris fájl mentése.
    # --------------------------------------------------------
    quadtree_path = os.path.join(image_output_dir, "quadtree.qtc")

    encode_start = time.perf_counter()
    root = build_quadtree(
        image=original,
        x=0,
        y=0,
        width=original.shape[1],
        height=original.shape[0],
        threshold=threshold,
        max_depth=max_depth,
        depth=0,
    )
    save_quadtree_binary(root, original.shape, quadtree_path)
    quadtree_encoding_time = time.perf_counter() - encode_start

    decode_start = time.perf_counter()
    quadtree_decoded = load_quadtree_binary(quadtree_path)
    quadtree_decoding_time = time.perf_counter() - decode_start

    # A rekonstruált kép csak szemléltetésre kerül PNG-be mentésre.
    # A Quadtree fájlmérethez NEM ennek a PNG-nek a méretét használjuk.
    quadtree_preview_path = os.path.join(
        image_output_dir, "quadtree_reconstructed.png"
    )
    save_image(quadtree_decoded, quadtree_preview_path)

    results.append(
        build_result_record(
            image_name=image_name,
            method="Quadtree",
            parameters=f"threshold={threshold}; max_depth={max_depth}",
            original=original,
            decoded=quadtree_decoded,
            compressed_path=quadtree_path,
            encoding_time=quadtree_encoding_time,
            decoding_time=quadtree_decoding_time,
            leaf_count=count_leaves(root),
            max_tree_depth=tree_depth(root),
        )
    )

    # --------------------------------------------------------
    # 2) JPEG
    # --------------------------------------------------------
    jpeg_path = os.path.join(image_output_dir, f"jpeg_q{jpeg_quality}.jpg")
    jpeg_encoding_time = encode_jpeg(
        original, jpeg_path, quality=jpeg_quality
    )
    jpeg_decoded, jpeg_decoding_time = decode_standard_image(jpeg_path)

    results.append(
        build_result_record(
            image_name=image_name,
            method="JPEG",
            parameters=f"quality={jpeg_quality}",
            original=original,
            decoded=jpeg_decoded,
            compressed_path=jpeg_path,
            encoding_time=jpeg_encoding_time,
            decoding_time=jpeg_decoding_time,
        )
    )

    # --------------------------------------------------------
    # 3) PNG
    # --------------------------------------------------------
    png_path = os.path.join(image_output_dir, "png_lossless.png")
    png_encoding_time = encode_png(original, png_path)
    png_decoded, png_decoding_time = decode_standard_image(png_path)

    results.append(
        build_result_record(
            image_name=image_name,
            method="PNG",
            parameters="lossless",
            original=original,
            decoded=png_decoded,
            compressed_path=png_path,
            encoding_time=png_encoding_time,
            decoding_time=png_decoding_time,
        )
    )

    return results, original, root, quadtree_decoded



# ============================================================
# QUADTREE PARAMÉTERKERESÉS / GRID SEARCH
# ============================================================
def evaluate_quadtree_configuration(
    original,
    image_name,
    threshold,
    max_depth,
    temp_qtc_path,
):
    """Egy Quadtree-paraméterkombináció teljes mérése.

    A mérés ugyanazokat a mutatókat számolja, mint a fő összehasonlítás:
    tényleges .qtc fájlméret, MSE, PSNR, SSIM, kódolási/dekódolási idő,
    levélcsomópontok száma és tényleges famélység.
    """
    encode_start = time.perf_counter()
    root = build_quadtree(
        image=original,
        x=0,
        y=0,
        width=original.shape[1],
        height=original.shape[0],
        threshold=threshold,
        max_depth=max_depth,
        depth=0,
    )
    save_quadtree_binary(root, original.shape, temp_qtc_path)
    encoding_time = time.perf_counter() - encode_start

    decode_start = time.perf_counter()
    decoded = load_quadtree_binary(temp_qtc_path)
    decoding_time = time.perf_counter() - decode_start

    record = build_result_record(
        image_name=image_name,
        method="Quadtree",
        parameters=f"threshold={threshold}; max_depth={max_depth}",
        original=original,
        decoded=decoded,
        compressed_path=temp_qtc_path,
        encoding_time=encoding_time,
        decoding_time=decoding_time,
        leaf_count=count_leaves(root),
        max_tree_depth=tree_depth(root),
    )
    record["threshold"] = threshold
    record["max_depth_setting"] = max_depth
    return record


def run_quadtree_grid_search(
    image_path,
    threshold_values,
    max_depth_values,
    target_ssim=TARGET_SSIM,
    output_root=OUTPUT_DIR,
):
    """Automatikusan megkeresi a Quadtree jó paraméterkombinációit.

    Választási szabály:
      1. SSIM >= target_ssim konfigurációk közül a legkisebb .qtc fájl.
      2. Ha egyik sem éri el a célt, a legnagyobb SSIM-et adó konfiguráció.
    """
    original = load_image_color(image_path)
    image_name = os.path.basename(image_path)
    image_stem = os.path.splitext(image_name)[0]
    image_output_dir = os.path.join(output_root, image_stem)
    os.makedirs(image_output_dir, exist_ok=True)

    temp_qtc_path = os.path.join(image_output_dir, "quadtree_grid_temp.qtc")
    search_results = []

    print(f"  Automatikus Quadtree-keresés ({len(threshold_values) * len(max_depth_values)} kombináció)...")

    for threshold in threshold_values:
        for max_depth in max_depth_values:
            record = evaluate_quadtree_configuration(
                original=original,
                image_name=image_name,
                threshold=threshold,
                max_depth=max_depth,
                temp_qtc_path=temp_qtc_path,
            )
            search_results.append(record)

    # Minden mérés mentése külön CSV-be.
    grid_csv_path = os.path.join(image_output_dir, "quadtree_grid_search.csv")
    save_grid_search_csv(search_results, grid_csv_path)

    valid = [r for r in search_results if r["ssim"] >= target_ssim]
    if valid:
        best = min(
            valid,
            key=lambda r: (r["file_size_bytes"], -r["ssim"], r["encoding_time_s"]),
        )
        selection_note = f"SSIM >= {target_ssim:.2f} mellett legkisebb fájl"
    else:
        best = max(
            search_results,
            key=lambda r: (r["ssim"], -r["file_size_bytes"]),
        )
        selection_note = (
            f"Nem volt SSIM >= {target_ssim:.2f}; ezért a legjobb elért SSIM"
        )

    # A kiválasztott konfigurációt újrafuttatjuk és végleges fájlba mentjük,
    # hogy a méret és a kép is megmaradjon.
    best_qtc_path = os.path.join(image_output_dir, "quadtree_best.qtc")
    encode_start = time.perf_counter()
    best_root = build_quadtree(
        image=original,
        x=0,
        y=0,
        width=original.shape[1],
        height=original.shape[0],
        threshold=best["threshold"],
        max_depth=best["max_depth_setting"],
        depth=0,
    )
    save_quadtree_binary(best_root, original.shape, best_qtc_path)
    best_encoding_time = time.perf_counter() - encode_start

    decode_start = time.perf_counter()
    best_decoded = load_quadtree_binary(best_qtc_path)
    best_decoding_time = time.perf_counter() - decode_start

    best_record = build_result_record(
        image_name=image_name,
        method="Quadtree_AUTO",
        parameters=(
            f"threshold={best['threshold']}; max_depth={best['max_depth_setting']}; "
            f"selection={selection_note}"
        ),
        original=original,
        decoded=best_decoded,
        compressed_path=best_qtc_path,
        encoding_time=best_encoding_time,
        decoding_time=best_decoding_time,
        leaf_count=count_leaves(best_root),
        max_tree_depth=tree_depth(best_root),
    )

    best_preview_path = os.path.join(image_output_dir, "quadtree_best_reconstructed.png")
    save_image(best_decoded, best_preview_path)

    if os.path.exists(temp_qtc_path):
        os.remove(temp_qtc_path)

    print(
        f"  Kiválasztva: threshold={best['threshold']}, "
        f"max_depth={best['max_depth_setting']}, "
        f"SSIM={best_record['ssim']:.4f}, "
        f"méret={best_record['file_size_kb']:.2f} KB"
    )

    return best_record, search_results


def save_grid_search_csv(results, path):
    if not results:
        return

    fieldnames = [
        "image",
        "threshold",
        "max_depth_setting",
        "file_size_bytes",
        "file_size_kb",
        "compression_factor",
        "mse",
        "psnr_db",
        "ssim",
        "encoding_time_s",
        "decoding_time_s",
        "leaf_count",
        "tree_depth",
    ]

    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

# ============================================================
# CSV MENTÉS
# ============================================================
def save_results_csv(results, path):
    if not results:
        return

    fieldnames = [
        "image",
        "method",
        "parameters",
        "raw_rgb_bytes",
        "file_size_bytes",
        "file_size_kb",
        "compression_factor",
        "mse",
        "psnr_db",
        "ssim",
        "encoding_time_s",
        "decoding_time_s",
        "leaf_count",
        "tree_depth",
    ]

    try:
        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

    except PermissionError:
        base, ext = os.path.splitext(path)

        counter = 1
        new_path = f"{base}_{counter}{ext}"

        while os.path.exists(new_path):
            counter += 1
            new_path = f"{base}_{counter}{ext}"

        with open(new_path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(results)

        print(
            f"\nFIGYELEM: '{path}' meg van nyitva vagy zárolva."
            f"\nAz eredményeket ezért ide mentettem: {new_path}"
        )


# ============================================================
# SZÖVEGES EREDMÉNYKIÍRÁS
# ============================================================
def print_results_table(results):
    print("\n===== ÖSSZEHASONLÍTÁSI EREDMÉNYEK =====")

    for result in results:
        psnr_value = result["psnr_db"]
        psnr_text = "inf" if math.isinf(psnr_value) else f"{psnr_value:.4f}"

        print(
            f"{result['image']:20s} | "
            f"{result['method']:8s} | "
            f"méret={result['file_size_kb']:.2f} KB | "
            f"tényező={result['compression_factor']:.4f} | "
            f"MSE={result['mse']:.4f} | "
            f"PSNR={psnr_text} dB | "
            f"SSIM={result['ssim']:.4f} | "
            f"enc={result['encoding_time_s']:.6f}s | "
            f"dec={result['decoding_time_s']:.6f}s"
        )


# ============================================================
# VIZUALIZÁCIÓS FÜGGVÉNYEK (AZ EREDETI KÓDBÓL MEGTARTVA)
# ============================================================
def show_results(original, compressed, root, draw_boundaries=True):
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))

    axes[0].imshow(np.clip(original, 0, 255).astype(np.uint8))
    axes[0].set_title("Eredeti kép")
    axes[0].axis("off")

    axes[1].imshow(np.clip(compressed, 0, 255).astype(np.uint8))
    axes[1].set_title("Quadtree tömörített kép")
    axes[1].axis("off")

    if draw_boundaries:
        leaves = collect_leaf_nodes(root)
        for leaf in leaves:
            rect = Rectangle(
                (leaf.x, leaf.y),
                leaf.width,
                leaf.height,
                fill=False,
                linewidth=0.3,
                edgecolor="black",
            )
            axes[1].add_patch(rect)

    plt.tight_layout()
    plt.show()


def save_phase_image_with_boundaries(image_array, nodes, path, title=None):
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.imshow(np.clip(image_array, 0, 255).astype(np.uint8))
    ax.axis("off")

    if title is not None:
        ax.set_title(title)

    for node in nodes:
        rect = Rectangle(
            (node.x, node.y),
            node.width,
            node.height,
            fill=False,
            linewidth=0.3,
            edgecolor="black",
        )
        ax.add_patch(rect)

    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", pad_inches=0.1, dpi=200)
    plt.close(fig)


def save_quadtree_phases(
    root,
    original_shape,
    max_phase_depth,
    output_dir="phases",
    draw_boundaries=True,
):
    os.makedirs(output_dir, exist_ok=True)

    for depth in range(max_phase_depth + 1):
        phase_image = np.zeros(original_shape, dtype=np.float32)
        reconstruct_until_depth(root, phase_image, depth)
        active_nodes = collect_nodes_until_depth(root, depth)

        filename = os.path.join(output_dir, f"phase_depth_{depth}.png")

        if draw_boundaries:
            save_phase_image_with_boundaries(
                phase_image,
                active_nodes,
                filename,
                title=f"Fáziskép - mélység {depth}",
            )
        else:
            save_image(phase_image, filename)


def save_image(array, path):
    clipped = np.clip(array, 0, 255).astype(np.uint8)
    Image.fromarray(clipped, mode="RGB").save(path)


def build_graph_from_quadtree(
    node,
    graph=None,
    parent_id=None,
    counter=None,
    max_draw_depth=None,
):
    if graph is None:
        graph = nx.DiGraph()

    if counter is None:
        counter = [0]

    node_id = counter[0]
    counter[0] += 1

    if max_draw_depth is not None and node.depth > max_draw_depth:
        return graph

    label = (
        f"d={node.depth}\n"
        f"{'leaf' if node.is_leaf else 'node'}\n"
        f"({node.x},{node.y})\n"
        f"{node.width}x{node.height}"
    )

    graph.add_node(node_id, label=label, depth=node.depth)

    if parent_id is not None:
        graph.add_edge(parent_id, node_id)

    if not node.is_leaf:
        for child in node.children:
            build_graph_from_quadtree(
                child,
                graph=graph,
                parent_id=node_id,
                counter=counter,
                max_draw_depth=max_draw_depth,
            )

    return graph


def hierarchical_layout_by_levels(graph):
    levels = {}

    for node_id, data in graph.nodes(data=True):
        depth = data["depth"]
        levels.setdefault(depth, []).append(node_id)

    pos = {}

    for depth in sorted(levels.keys()):
        nodes_at_level = levels[depth]
        count = len(nodes_at_level)

        for i, node_id in enumerate(nodes_at_level):
            x = 0.5 if count == 1 else i / (count - 1)
            y = -depth
            pos[node_id] = (x, y)

    return pos


def draw_quadtree_tree(root, max_draw_depth=3):
    graph = build_graph_from_quadtree(
        root, max_draw_depth=max_draw_depth
    )
    pos = hierarchical_layout_by_levels(graph)
    labels = nx.get_node_attributes(graph, "label")

    plt.figure(figsize=(14, 8))
    nx.draw(
        graph,
        pos,
        labels=labels,
        with_labels=True,
        node_size=1800,
        font_size=7,
        arrows=False,
    )
    plt.title("Quadtree fa struktúra (szintekre rendezve)")
    plt.axis("off")
    plt.show()


# ============================================================
# FŐPROGRAM
# ============================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_results = []
    processed_images = 0

    for image_path in TEST_IMAGES:
        if not os.path.exists(image_path):
            print(
                f"FIGYELEM: '{image_path}' nem található, ezért kihagyom. "
                "Ha nálad más a fájlnév, írd át a TEST_IMAGES listában."
            )
            continue

        print(f"\nFeldolgozás: {image_path}")

        results, original, root, quadtree_decoded = compare_compression_methods(
            image_path=image_path,
            threshold=QUADTREE_THRESHOLD,
            max_depth=QUADTREE_MAX_DEPTH,
            jpeg_quality=JPEG_QUALITY,
            output_root=OUTPUT_DIR,
        )

        all_results.extend(results)

        # A baseline után automatikusan megkeressük a Quadtree jobb
        # threshold + max_depth kombinációját is.
        best_auto_record, _ = run_quadtree_grid_search(
            image_path=image_path,
            threshold_values=QUADTREE_THRESHOLD_VALUES,
            max_depth_values=QUADTREE_MAX_DEPTH_VALUES,
            target_ssim=TARGET_SSIM,
            output_root=OUTPUT_DIR,
        )
        all_results.append(best_auto_record)

        processed_images += 1

        if SHOW_VISUALS:
            image_stem = os.path.splitext(os.path.basename(image_path))[0]
            phase_dir = os.path.join(OUTPUT_DIR, image_stem, "phases")

            save_quadtree_phases(
                root=root,
                original_shape=original.shape,
                max_phase_depth=min(QUADTREE_MAX_DEPTH, tree_depth(root)),
                output_dir=phase_dir,
                draw_boundaries=True,
            )

            show_results(
                original,
                quadtree_decoded,
                root,
                draw_boundaries=True,
            )
            draw_quadtree_tree(root, max_draw_depth=4)

    if processed_images == 0:
        print(
            "\nNem találtam feldolgozható tesztképet. "
            "Állítsd be a TEST_IMAGES listában a saját három képed fájlnevét."
        )
        return

    csv_path = os.path.join(OUTPUT_DIR, "comparison_results.csv")
    save_results_csv(all_results, csv_path)
    print_results_table(all_results)

    print(f"\nCSV eredmények elmentve: {csv_path}")
    print(
        "Minden kép saját mappájában létrejött a quadtree_grid_search.csv is, "
        "amely az összes automatikusan kipróbált paraméterkombinációt tartalmazza."
    )
    print(
        "A tömörítési tényező minden módszernél: "
        "nyers RGB byte / tényleges tömörített fájl byte."
    )


if __name__ == "__main__":
    main()
