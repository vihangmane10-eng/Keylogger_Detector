import socket

HOST = "127.0.0.1"
PORT = 5050

server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

server.bind((HOST, PORT))
server.listen(5)

print("=" * 50)
print("SAFE TEST SERVER")
print("=" * 50)
print("Listening on:", HOST, PORT)
print("Waiting for simulator...")
print("Press CTRL+C to stop.")
print("=" * 50)

try:

    while True:

        conn, address = server.accept()

        print()
        print("[SERVER] Connection established:", address)

        try:
            while True:

                data = conn.recv(4096)

                if not data:
                    print("[SERVER] Client disconnected.")
                    break

                print("[SERVER] Received:", data.decode(errors="ignore"))

        except Exception as e:
            print("[SERVER] Connection error:", e)

        finally:
            conn.close()

except KeyboardInterrupt:
    print()
    print("[SERVER] Stopping...")

finally:
    server.close()
    print("[SERVER] Server closed.")