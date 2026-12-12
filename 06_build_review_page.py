"""
Step 6: Build a gallery page for reviewing the sample.

Open review_round<N>.html in a browser. Every sampled cell is shown as one satellite
image in a grid, with the Earth Index cell (about 320 x 320 m) marked by a yellow square
in the middle. Under each image, click Mine, Not a mine or Unsure.

Labelling rule, shown on the page so every round is judged the same way:
  Mine       = visible mining (bare sand, tailings ponds, dug-up ground) in a clear part
               of the square, even if the rest is forest
  Not a mine = only forest, river, village or fields
  Unsure     = can't tell what it is, e.g. a natural sandbank or a clear-cut

Neither the model's probability nor the cell's group is shown, to keep the review blind.
The imagery is Esri World Imagery: sharp, but it may be from a different year than the
Sentinel-2 data the model was trained on.

Answers are kept in the browser while you work. Click "Download CSV" when done and
save the file in the data folder.

Usage:  python 06_build_review_page.py [round]      (round defaults to 1)
Input:  data/review_sample_round<N>.csv (from step 5)
Output: review_round<N>.html
"""
import json
import math
import sys

import pandas as pd

from mining_model import labels_file, read_round_number, review_page_file, sample_file

IMAGE_EXPORT_URL = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
                    "World_Imagery/MapServer/export")
IMAGE_SIZE_PIXELS = 400
CELL_SIZE_METERS = 320
# Show some surroundings, since a mine is easier to recognise next to its tailings and ponds.
VIEW_SIZE_METERS = 900
METERS_PER_DEGREE = 111320

PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Review mines</title>
<style>
  body { margin: 0; font-family: system-ui, sans-serif; background: #111; color: #eee; }
  header { position: sticky; top: 0; z-index: 1; background: #111; display: flex; align-items: center;
           gap: 16px; padding: 12px 16px; border-bottom: 1px solid #333; }
  main { display: grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap: 16px; padding: 16px; }
  .card { background: #1c1c1c; border: 3px solid #1c1c1c; border-radius: 8px; overflow: hidden; }
  .card.mine { border-color: #22c55e; }
  .card.not_mine { border-color: #ef4444; }
  .card.unsure { border-color: #a3a3a3; }
  .image { position: relative; aspect-ratio: 1; background: #222; }
  .image img { width: 100%; height: 100%; display: block; }
  .cell-outline { position: absolute; border: 2px solid #facc15; pointer-events: none;
                  left: __OUTLINE_OFFSET__%; top: __OUTLINE_OFFSET__%;
                  width: __OUTLINE_SIZE__%; height: __OUTLINE_SIZE__%; }
  .number { position: absolute; top: 6px; left: 8px; font-weight: 600; text-shadow: 0 0 4px #000; }
  .buttons { display: flex; gap: 6px; padding: 8px; }
  button { flex: 1; font-size: 14px; padding: 8px; border-radius: 6px; border: 0; cursor: pointer;
           background: #333; color: #eee; }
  .card.mine .mine-button { background: #22c55e; color: #000; }
  .card.not_mine .not-mine-button { background: #ef4444; }
  .card.unsure .unsure-button { background: #a3a3a3; color: #000; }
  #download { flex: 0; white-space: nowrap; background: #3b82f6; }
  details { margin: 16px 16px 0; background: #1c1c1c; border-radius: 8px; padding: 12px 16px; }
  summary { cursor: pointer; font-weight: 600; }
  .legend { display: grid; grid-template-columns: repeat(auto-fill, minmax(340px, 1fr));
            gap: 10px 24px; margin-top: 12px; }
  .legend-item { display: flex; gap: 10px; align-items: flex-start; font-size: 14px; line-height: 1.35; }
  .swatch { flex: 0 0 28px; height: 28px; border-radius: 4px; border: 1px solid #555; }
  .verdict-mine { color: #22c55e; font-weight: 600; }
  .verdict-not-mine { color: #ef4444; font-weight: 600; }
  .verdict-depends { color: #a3a3a3; font-weight: 600; }
</style></head><body>
<header>
  <div>
    <strong>Round __ROUND__: is there mining inside the yellow square?</strong><br>
    <small><b>Mine</b> = sand, ponds or dug-up ground in a clear part of the square, even if the rest is forest
    · <b>Not a mine</b> = only forest, river, village or fields
    · <b>Unsure</b> = can't tell what it is</small>
  </div>
  <span style="flex: 1"></span>
  <span id="progress"></span>
  <button id="download" onclick="downloadAnswers()">Download CSV</button>
</header>
<details open>
  <summary>What the colours mean (click to hide)</summary>
  <div class="legend">
    <div class="legend-item"><span class="swatch" style="background: #d9c9a3"></span>
      <div><span class="verdict-mine">Mine.</span> <b>Beige, white or pale yellow ground</b>:
      bare sand and gravel the miners have dug up and washed. Usually in messy patches mixed with ponds.</div></div>
    <div class="legend-item"><span class="swatch" style="background: #c98a3c"></span>
      <div><span class="verdict-mine">Mine.</span> <b>Orange, gold or brown ponds</b>:
      fresh mining pits full of muddy water. A strong sign of active mining.</div></div>
    <div class="legend-item"><span class="swatch" style="background: #7fb59a"></span>
      <div><span class="verdict-mine">Mine.</span> <b>Light green or turquoise ponds</b>:
      settled mining ponds, coloured by fine clay. Many small ponds side by side is typical.</div></div>
    <div class="legend-item"><span class="swatch" style="background: #3b6fb0"></span>
      <div><span class="verdict-mine">Usually mine.</span> <b>Small bright blue spots</b>:
      plastic tarps on miners' camps. A natural lake can also look blue when it reflects the sky.</div></div>
    <div class="legend-item"><span class="swatch" style="background: #1d2620"></span>
      <div><span class="verdict-depends">Depends.</span> <b>Black or very dark water</b>:
      old abandoned ponds (mine, if there is sand around them) or natural forest lakes
      (not a mine: smooth, curved shape surrounded by forest).</div></div>
    <div class="legend-item"><span class="swatch" style="background: #8c7a5b"></span>
      <div><span class="verdict-depends">Depends.</span> <b>Brown river with sandbanks</b>:
      natural if the sand sits on the inside of the river bends. Mining if there are pits and ponds along it.</div></div>
    <div class="legend-item"><span class="swatch" style="background: #9a9a9a"></span>
      <div><span class="verdict-depends">Depends.</span> <b>Grey</b>: roads, roofs and villages (not a mine),
      or grey dug-up gravel (mine). Hazy grey over everything is just cloud or haze.</div></div>
    <div class="legend-item"><span class="swatch" style="background: #2f4a2a"></span>
      <div><span class="verdict-not-mine">Not a mine.</span> <b>Dark green, bumpy texture</b>: rainforest.</div></div>
    <div class="legend-item"><span class="swatch" style="background: #8fae5d"></span>
      <div><span class="verdict-not-mine">Not a mine.</span> <b>Smooth light green, straight edges</b>:
      fields, pasture or regrowing forest. Mining rarely leaves straight lines.</div></div>
  </div>
</details>
<main id="gallery"></main>
<script>
const CELLS = __CELLS__;
const ANSWER_LABELS = { mine: "Mine", not_mine: "Not a mine", unsure: "Unsure" };
// One storage key per sample, so answers from an older sample are never mixed in.
const STORAGE_KEY = "mine_review_" + CELLS.length + "_" + CELLS[0].id;
const answers = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");

function buildCard(cell, position) {
    const card = document.createElement("div");
    card.className = "card " + (answers[cell.id] || "");
    card.innerHTML = `
        <div class="image">
            <img src="${cell.image_url}" loading="lazy" alt="Satellite image of cell ${position}">
            <div class="cell-outline"></div>
            <span class="number">${position}</span>
        </div>
        <div class="buttons">
            <button class="mine-button">Mine</button>
            <button class="not-mine-button">Not a mine</button>
            <button class="unsure-button">Unsure</button>
        </div>`;
    const buttons = card.querySelectorAll("button");
    Object.keys(ANSWER_LABELS).forEach((answer, index) => {
        buttons[index].onclick = () => saveAnswer(cell, card, answer);
    });
    return card;
}

function saveAnswer(cell, card, answer) {
    answers[cell.id] = answer;
    localStorage.setItem(STORAGE_KEY, JSON.stringify(answers));
    card.className = "card " + answer;
    updateProgress();
}

function updateProgress() {
    const answered = Object.keys(answers).length;
    const mineCount = Object.values(answers).filter(answer => answer === "mine").length;
    document.getElementById("progress").textContent =
        `${answered} of ${CELLS.length} reviewed · ${mineCount} mines`;
}

function downloadAnswers() {
    const rows = ["id,answer"];
    for (const cell of CELLS) {
        if (answers[cell.id]) {
            rows.push(`${cell.id},${answers[cell.id]}`);
        }
    }
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([rows.join("\\n")], { type: "text/csv" }));
    link.download = "__LABELS_FILE_NAME__";
    link.click();
}

const gallery = document.getElementById("gallery");
CELLS.forEach((cell, index) => gallery.appendChild(buildCard(cell, index + 1)));
updateProgress();
</script></body></html>
"""


def build_image_url(lon, lat):
    """
    Build the URL of a square satellite image centred on a cell.

    Args:
        lon: longitude of the cell centre.
        lat: latitude of the cell centre.

    Returns:
        URL that returns a JPEG of VIEW_SIZE_METERS x VIEW_SIZE_METERS around the cell.
    """
    half_view = VIEW_SIZE_METERS / 2
    lat_offset = half_view / METERS_PER_DEGREE
    # A degree of longitude gets shorter away from the equator.
    lon_offset = half_view / (METERS_PER_DEGREE * math.cos(math.radians(lat)))
    bbox = f"{lon - lon_offset},{lat - lat_offset},{lon + lon_offset},{lat + lat_offset}"

    return (f"{IMAGE_EXPORT_URL}?bbox={bbox}&bboxSR=4326&imageSR=3857"
            f"&size={IMAGE_SIZE_PIXELS},{IMAGE_SIZE_PIXELS}&format=jpg&f=image")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    round_number = read_round_number("Build the review gallery for a round.")

    sample = pd.read_csv(sample_file(round_number))
    # Only id and image go into the page; group and probability stay hidden for a blind review.
    # Ids are sent as text because 16-digit numbers are at the edge of what JavaScript stores exactly.
    cells = [{"id": str(row.id), "image_url": build_image_url(row.lon, row.lat)}
             for row in sample.itertuples()]

    outline_size = 100 * CELL_SIZE_METERS / VIEW_SIZE_METERS
    page = (PAGE_TEMPLATE
            .replace("__CELLS__", json.dumps(cells))
            .replace("__OUTLINE_SIZE__", f"{outline_size:.1f}")
            .replace("__OUTLINE_OFFSET__", f"{(100 - outline_size) / 2:.1f}")
            .replace("__ROUND__", str(round_number))
            .replace("__LABELS_FILE_NAME__", labels_file(round_number).split("/")[-1]))

    output_file = review_page_file(round_number)
    with open(output_file, "w", encoding="utf-8") as page_file:
        page_file.write(page)
    print(f"Saved {output_file} with {len(cells)} images - open it in a browser")
    print(f"When done, put the downloaded file at {labels_file(round_number)}")


if __name__ == "__main__":
    main()
