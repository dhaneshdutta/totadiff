import uvicorn
from ..completer.server import app

def start_playground(host: str = "127.0.0.1", port: int = 7860):
    print(f"Starting TotaDiff Interactive Playground at http://{host}:{port}")
    uvicorn.run(app, host=host, port=port, log_level="info")

if __name__ == "__main__":
    start_playground()
