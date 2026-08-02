"""Lightweight Python web server to host the Patient Stratification dashboard."""

import http.server
import os
import socketserver
import webbrowser

PORT = 8000


class DashboardHTTPRequestHandler(http.server.SimpleHTTPRequestHandler):
    """Custom request handler that disables caching for developer convenience."""

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        super().end_headers()


def main():
    # Ensure the working directory is the project root folder
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))
    os.chdir(project_root)

    # Validate output dashboard data exists
    dashboard_data_file = os.path.join("outputs", "dashboard_data.json")
    if not os.path.exists(dashboard_data_file):
        print(
            "Warning: outputs/dashboard_data.json was not found. "
            "Please run scripts/train.py to generate pipeline results first."
        )

    # Start TCP server
    # Allow port reuse to prevent 'Address already in use' errors
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.TCPServer(("", PORT), DashboardHTTPRequestHandler) as httpd:
        print(f"\n==================================================")
        print(f"RA Patient Stratification Server successfully started.")
        print(f"Local Host URL: http://localhost:{PORT}/dashboard/index.html")
        print(f"Press Ctrl+C to terminate.")
        print(f"==================================================\n")

        # Automatically launch web browser
        webbrowser.open(f"http://localhost:{PORT}/dashboard/index.html")

        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nServer shutting down. Goodbye!")


if __name__ == "__main__":
    main()
