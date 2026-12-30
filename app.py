"""Streamlit dashboard for number-plate-reader (synthetic sample data).

Run: ``streamlit run app.py`` — imports are guarded so tests and tooling can
import this file without Streamlit installed or running.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

try:
    import streamlit as st
except ImportError:  # pragma: no cover - dashboard-only dependency
    st = None


def main() -> None:
    if st is None:
        raise SystemExit("streamlit is not installed; run: pip install -r requirements.txt")

    from number_plate_reader.generator import generate_plate
    from number_plate_reader.ocr import read_plate
    from number_plate_reader.sample import DEMO_NOW, build_demo_log

    st.set_page_config(page_title="Number Plate Reader", layout="wide")
    st.title("Number Plate Reader")
    st.caption("Offline plate reading for Pakistani parking/security gates — synthetic demo data")

    tab_read, tab_gate = st.tabs(["Read a Plate", "Gate Log"])

    with tab_read:
        seed = st.number_input("Synthetic plate seed", min_value=0, value=7, step=1)
        augment = st.checkbox("Add noise / rotation / blur", value=True)
        scene = st.checkbox("Cluttered gate background", value=False)
        image, plate = generate_plate(seed=int(seed), augment=augment, scene=scene)
        result = read_plate(image)
        col_img, col_out = st.columns(2)
        with col_img:
            st.image(image, caption=f"Synthetic plate: {plate}", use_container_width=True)
        with col_out:
            st.metric("Read as", result.text or "—", f"{result.confidence:.0%} confidence")
            st.write(result.roman_urdu_summary())
            st.dataframe(
                [{"char": c.char, "confidence": round(c.confidence, 3),
                  "top-3": ", ".join(t.char for t in c.top_k[:3])}
                 for c in result.characters],
                use_container_width=True,
            )
        uploaded = st.file_uploader("…or upload a plate image", type=["png", "jpg", "jpeg"])
        if uploaded is not None:
            from PIL import Image
            uploaded_result = read_plate(Image.open(uploaded))
            st.success(f"Uploaded image read as: {uploaded_result.text} "
                       f"({uploaded_result.confidence:.0%} confidence)")
            st.write(uploaded_result.roman_urdu_summary())

    with tab_gate:
        log = build_demo_log()
        stats = log.analytics(now=DEMO_NOW)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total entries", stats["total_entries"])
        c2.metric("Inside now", stats["currently_inside"])
        c3.metric("Overstays", stats["overstays"])
        c4.metric("Avg stay (min)", f"{stats['average_stay_minutes']:.0f}")
        st.dataframe([{**r.to_row(), "inside": r.is_inside} for r in log.records],
                     use_container_width=True)
        st.bar_chart(stats["entries_per_hour"])


if __name__ == "__main__":
    main()
