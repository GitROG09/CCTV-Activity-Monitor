import logging
import os
from pathlib import Path
import shutil
import tempfile
import uuid

from nicegui import app as nicegui_app, run, ui
from nicegui.events import UploadEventArguments

from src.detection.video_processor import ProcessingSummary, process_video


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "videos"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024
ALLOWED_EXTENSIONS = {".mp4", ".mpg", ".mpeg"}
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("cctv_activity_monitor")

nicegui_app.add_static_files("/processed", OUTPUT_DIR, max_cache_age=0)


@ui.page("/")
def dashboard() -> None:
    ui.add_head_html(
        """
        <style>
            :root { color-scheme: dark; }
            body {
                background:
                    radial-gradient(ellipse at 12% 0%, rgba(35, 115, 180, .20), transparent 34%),
                    radial-gradient(ellipse at 92% 8%, rgba(22, 185, 164, .12), transparent 28%),
                    #07111f;
                color: #e8f0fb;
            }
            .nicegui-content { max-width: 1440px; margin: 0 auto; }
            .glass-card {
                background: linear-gradient(145deg, rgba(20, 36, 57, .96), rgba(13, 26, 43, .96));
                border: 1px solid rgba(148, 174, 204, .16);
                border-radius: 20px;
                box-shadow: 0 18px 48px rgba(0, 0, 0, .20);
            }
            .muted { color: #91a5bd; }
            .accent-text {
                background: linear-gradient(90deg, #6ee7d8, #67adff);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            .q-linear-progress { border-radius: 999px; }
            .q-btn { border-radius: 12px; }
            .q-uploader {
                background: rgba(8, 20, 35, .76);
                color: #e8f0fb;
                border: 1px dashed rgba(110, 231, 216, .48);
                border-radius: 14px;
            }
            .q-uploader__header {
                color: #e8f0fb;
                background: linear-gradient(110deg, #123f54, #173b63);
            }
            .q-uploader__list {
                min-height: 36px;
                background: transparent;
            }
            .q-uploader__title, .q-uploader__subtitle { color: #d7e4f2; }
        </style>
        """
    )

    state: dict[str, object] = {
        "input_path": None,
        "processing": False,
        "progress": 0.0,
        "progress_text": "Upload a video to begin.",
        "result": None,
    }

    with ui.column().classes("w-full px-5 py-7 gap-6"):
        with ui.row().classes("w-full items-center justify-between gap-4"):
            with ui.row().classes("items-center gap-4"):
                with ui.element("div").classes(
                    "w-14 h-14 rounded-2xl flex items-center justify-center "
                    "bg-gradient-to-br from-teal-400 to-blue-500 shadow-lg"
                ):
                    ui.icon("radar", size="30px").classes("text-slate-950")
                with ui.column().classes("gap-0"):
                    ui.label("SPATIAL-AWARE CCTV").classes(
                        "text-xs font-bold tracking-[.24em] text-teal-300"
                    )
                    ui.label("Activity Monitor").classes("text-3xl font-bold tracking-tight")
            ui.label("LOCAL VIDEO ANALYSIS  ·  YOLOv8  ·  MEDIAPIPE").classes(
                "hidden md:block text-xs tracking-widest muted"
            )

        with ui.card().classes("glass-card w-full p-6 md:p-8"):
            with ui.row().classes("w-full items-end justify-between gap-6"):
                with ui.column().classes("gap-2 max-w-3xl"):
                    ui.label("See movement in a new dimension").classes(
                        "text-3xl md:text-4xl font-bold leading-tight accent-text"
                    )
                    ui.label(
                        "Track pedestrians, estimate activity, and explore proximity "
                        "on a perspective-mapped radar."
                    ).classes("text-base md:text-lg muted")
                with ui.row().classes("gap-2 flex-wrap"):
                    ui.badge("ACTIVE", color="positive").props("outline")
                    ui.badge("IDLE", color="negative").props("outline")
                    ui.badge("GROUP PROXIMITY", color="warning").props("outline")

        with ui.element("div").classes("w-full grid grid-cols-1 lg:grid-cols-3 gap-5"):
            with ui.card().classes("glass-card w-full p-5"):
                with ui.row().classes("items-center gap-3 mb-4"):
                    ui.icon("movie", size="24px").classes("text-teal-300")
                    ui.label("01  ·  VIDEO SOURCE").classes("font-bold tracking-wide")
                ui.label("Choose a CCTV clip").classes("text-lg font-semibold")
                ui.label("MP4 and MPEG video · up to 2 GB").classes("text-sm muted mb-3")

                async def handle_upload(event: UploadEventArguments) -> None:
                    if state["processing"]:
                        ui.notify("Wait for the current video to finish.", type="warning")
                        return

                    original_name = Path(event.name).name
                    suffix = Path(original_name).suffix.lower()
                    if suffix not in ALLOWED_EXTENSIONS:
                        ui.notify("Please upload an MP4, MPG, or MPEG video.", type="negative")
                        return

                    temporary = tempfile.NamedTemporaryFile(
                        prefix="cctv_upload_",
                        suffix=suffix,
                        delete=False,
                    )
                    temporary_path = Path(temporary.name)
                    try:
                        await run.io_bound(shutil.copyfileobj, event.content, temporary)
                    except Exception:
                        temporary_path.unlink(missing_ok=True)
                        raise
                    finally:
                        temporary.close()

                    previous_path = state["input_path"]
                    if isinstance(previous_path, Path):
                        previous_path.unlink(missing_ok=True)
                    state["input_path"] = temporary_path
                    state["progress"] = 0.0
                    state["result"] = None
                    state["progress_text"] = f"Ready to process {original_name}"
                    upload_summary.set_text(f"Selected: {original_name}")
                    result_panel.clear()
                    with result_panel:
                        ui.label("Video ready for analysis.").classes("muted")
                        ui.label(
                            "Start analysis to generate the annotated camera/radar video."
                        ).classes("text-sm muted")
                    process_button.enable()
                    ui.notify("Video ready for analysis.", type="positive")

                uploader = ui.upload(
                    label="Drop a video here or browse",
                    auto_upload=True,
                    max_file_size=MAX_UPLOAD_BYTES,
                    on_upload=handle_upload,
                    on_rejected=lambda: ui.notify(
                        "Upload rejected. Check the file type and 2 GB size limit.",
                        type="negative",
                    ),
                ).props('accept=".mp4,.mpg,.mpeg"').classes("w-full")
                upload_summary = ui.label("No video selected").classes("text-sm muted mt-2")

                ui.separator().classes("my-5 opacity-20")
                ui.label("PIPELINE SETTINGS").classes(
                    "text-xs font-bold tracking-[.18em] text-slate-400"
                )
                ui.label("Detection confidence").classes("text-sm mt-3")
                confidence_slider = ui.slider(
                    min=0.05, max=0.50, value=0.15, step=0.05
                ).props("label label-always color=teal")
                ui.label("Tracker memory").classes("text-sm mt-3")
                track_slider = ui.slider(
                    min=30, max=200, value=150, step=10
                ).props("label label-always color=blue")
                ui.label(
                    "Higher confidence is stricter; longer memory can preserve IDs "
                    "through brief occlusions."
                ).classes("text-xs muted mt-1")

                async def start_processing() -> None:
                    input_path = state["input_path"]
                    if not isinstance(input_path, Path):
                        ui.notify("Upload a video before starting.", type="warning")
                        return
                    if state["processing"]:
                        return

                    output_path = OUTPUT_DIR / f"radar_{uuid.uuid4().hex}.mp4"
                    state["processing"] = True
                    state["progress"] = 0.0
                    state["progress_text"] = "Loading models and preparing video..."
                    state["result"] = None
                    process_button.disable()
                    uploader.disable()
                    result_panel.clear()
                    with result_panel:
                        ui.label("Analysis is underway").classes("text-lg font-semibold")
                        ui.label(
                            "Detection and pose inference run in the background. "
                            "You can keep this page open while progress updates."
                        ).classes("text-sm muted")

                    def record_progress(current: int, total: int) -> None:
                        state["progress"] = min(current / total, 1.0) if total > 0 else 0.0
                        state["progress_text"] = (
                            f"Analyzing frame {current:,} of {total:,}"
                            if total > 0
                            else f"Analyzed {current:,} frames"
                        )

                    try:
                        summary = await run.io_bound(
                            process_video,
                            input_path,
                            output_path,
                            float(confidence_slider.value),
                            int(track_slider.value),
                            record_progress,
                        )
                        state["progress"] = 1.0
                        state["progress_text"] = "Analysis complete."
                        state["result"] = summary
                        render_result(result_panel, summary)
                        ui.notify("Radar analysis complete.", type="positive")
                    except Exception as error:
                        logger.exception("Video processing failed")
                        state["progress_text"] = f"Processing failed: {error}"
                        result_panel.clear()
                        with result_panel:
                            ui.icon("error_outline", size="32px").classes("text-red-400")
                            ui.label("Unable to process this video").classes(
                                "text-lg font-semibold"
                            )
                            ui.label(str(error)).classes("text-sm text-red-200")
                        ui.notify("Processing failed. See the details in the results panel.", type="negative")
                    finally:
                        state["processing"] = False
                        uploader.enable()
                        process_button.enable()

                process_button = ui.button(
                    "Start video analysis",
                    icon="play_arrow",
                    on_click=start_processing,
                ).props("unelevated color=teal").classes("w-full mt-5 py-2 font-bold")
                process_button.disable()

            with ui.card().classes("glass-card w-full p-5 lg:col-span-2"):
                with ui.row().classes("w-full items-center justify-between"):
                    with ui.row().classes("items-center gap-3"):
                        ui.icon("monitor_heart", size="24px").classes("text-blue-300")
                        ui.label("02  ·  ANALYSIS").classes("font-bold tracking-wide")
                    status_badge = ui.badge("READY", color="grey").props("outline")

                ui.label("Processing status").classes("text-lg font-semibold mt-5")
                progress_bar = ui.linear_progress(value=0).props(
                    "color=teal track-color=blue-grey-9 rounded"
                ).classes("w-full mt-3")
                progress_text = ui.label(str(state["progress_text"])).classes(
                    "text-sm muted mt-2"
                )

                with ui.row().classes("w-full grid grid-cols-1 sm:grid-cols-3 gap-3 mt-6"):
                    with ui.card().classes("w-full bg-slate-900/70 border border-slate-700/60"):
                        ui.label("DETECTOR").classes("text-xs tracking-widest muted")
                        ui.label("YOLOv8s").classes("text-lg font-semibold mt-1")
                    with ui.card().classes("w-full bg-slate-900/70 border border-slate-700/60"):
                        ui.label("ACTIVITY MODEL").classes("text-xs tracking-widest muted")
                        ui.label("Random Forest").classes("text-lg font-semibold mt-1")
                    with ui.card().classes("w-full bg-slate-900/70 border border-slate-700/60"):
                        ui.label("POSE ENGINE").classes("text-xs tracking-widest muted")
                        ui.label("MediaPipe").classes("text-lg font-semibold mt-1")

                result_panel = ui.column().classes(
                    "w-full min-h-32 mt-5 p-4 rounded-xl bg-slate-950/50 "
                    "border border-slate-700/50"
                )
                with result_panel:
                    ui.label("Your annotated video will appear here.").classes("muted")
                    ui.label(
                        "It includes person IDs, ACTIVE/IDLE labels, and the radar view."
                    ).classes("text-sm muted")

                def sync_status() -> None:
                    progress_bar.set_value(float(state["progress"]))
                    progress_text.set_text(str(state["progress_text"]))
                    if state["processing"]:
                        status_badge.set_text("PROCESSING")
                        status_badge.props("color=warning")
                    elif state["result"] is not None:
                        status_badge.set_text("COMPLETE")
                        status_badge.props("color=positive")
                    elif str(state["progress_text"]).startswith("Processing failed:"):
                        status_badge.set_text("ERROR")
                        status_badge.props("color=negative")
                    elif state["input_path"] is not None:
                        status_badge.set_text("VIDEO READY")
                        status_badge.props("color=info")
                    else:
                        status_badge.set_text("READY")
                        status_badge.props("color=grey")

                ui.timer(0.3, sync_status)

        with ui.row().classes("w-full items-center justify-between pt-1"):
            ui.label("SPATIAL RADAR  ·  PER-PERSON TRACKING  ·  PROXIMITY GRAPH").classes(
                "text-xs tracking-widest muted"
            )
            ui.label("Runs locally on this machine").classes("text-xs muted")


def render_result(panel, summary: ProcessingSummary) -> None:
    panel.clear()
    with panel:
        with ui.row().classes("w-full items-center justify-between gap-3"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("check_circle", size="24px").classes("text-emerald-400")
                ui.label("Annotated radar video").classes("text-lg font-semibold")
            ui.button(
                "Download MP4",
                icon="download",
                on_click=lambda: ui.download(
                    summary.output_path,
                    filename="cctv_activity_radar.mp4",
                    media_type="video/mp4",
                ),
            ).props("unelevated color=teal")

        ui.video(f"/processed/{summary.output_path.name}", controls=True).classes(
            "w-full rounded-xl mt-3"
        )
        with ui.row().classes("gap-3 flex-wrap mt-2"):
            ui.badge(f"{summary.frames_processed:,} frames", color="blue-grey")
            ui.badge(f"{summary.unique_people} tracked IDs", color="blue-grey")
            ui.badge(f"{summary.fps:.1f} FPS", color="blue-grey")
            ui.badge(f"{summary.elapsed_seconds:.1f}s processing", color="blue-grey")


if __name__ in {"__main__", "__mp_main__"}:
    ui.run(
        title="Spatial-Aware CCTV Activity Monitor",
        host="127.0.0.1",
        port=int(os.environ.get("PORT", "8080")),
        reload=False,
        show=False,
    )
