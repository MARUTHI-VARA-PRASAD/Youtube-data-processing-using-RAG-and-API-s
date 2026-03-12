from backend.app import app
from config import settings


if __name__ == "__main__":
    try:
        app.run(host=settings.APP_HOST, port=settings.APP_PORT, debug=settings.APP_DEBUG)
    except KeyboardInterrupt:
        print("\nServer stopped cleanly.")
