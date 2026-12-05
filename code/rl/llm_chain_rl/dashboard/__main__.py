"""CLI entry point: python -m llm_chain_rl.dashboard --log-dir <path>"""
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Launch RL training visualization dashboard"
    )
    parser.add_argument(
        "--log-dir",
        required=True,
        help="Path to the run directory (e.g. /mnt/.../runs/my_grpo_run)",
    )
    parser.add_argument(
        "--port", type=int, default=7860, help="Port to serve on (default: 7860)"
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host. Use 0.0.0.0 to allow remote access (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--share", action="store_true", help="Create a public Gradio link"
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="Don't auto-open browser"
    )
    args = parser.parse_args()

    from .app import create_app

    app = create_app(args.log_dir)

    # 允许 Gradio 访问 log_dir 下的所有文件（视频、rollout json 等）
    # 解析为绝对路径，确保 Gradio 的安全检查能正确匹配
    log_dir_abs = os.path.realpath(args.log_dir)
    allowed = [log_dir_abs]

    # 如果 log_dir 是符号链接或 /mnt 路径，也加入原始路径
    if os.path.abspath(args.log_dir) != log_dir_abs:
        allowed.append(os.path.abspath(args.log_dir))

    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=not args.no_browser,
        allowed_paths=allowed,
    )


if __name__ == "__main__":
    sys.exit(main())
