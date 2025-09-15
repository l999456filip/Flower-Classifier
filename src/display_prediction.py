import tkinter as tk
import paho.mqtt.client as mqtt

MQTT_BROKER = "10.157.189.190"  # Update if needed
MQTT_PORT = 1883
MQTT_TOPIC = "phone/text"  # Topic to display prediction

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("Connected to MQTT Broker!")
        client.subscribe(MQTT_TOPIC)
        status_label.config(text=f"Connected to {MQTT_BROKER}", fg="green")
    else:
        print(f"Failed to connect, return code {rc}\n")
        status_label.config(text=f"Failed to connect", fg="red")

def on_message(client, userdata, msg):
    payload = msg.payload.decode()
    print(f"Received: {payload}")
    root.after(0, lambda: message_label.config(text=payload))

root = tk.Tk()
root.title("Live Prediction Display")
root.geometry("400x200")

main_frame = tk.Frame(root, padx=20, pady=20)
main_frame.pack(expand=True, fill="both")

status_label = tk.Label(main_frame, text="Connecting...", font=("Helvetica", 10), fg="orange")
status_label.pack(pady=(0, 10))

message_label = tk.Label(main_frame, text="< Waiting for prediction >", font=("Helvetica", 20))
message_label.pack(pady=10, expand=True)

client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message

try:
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
except Exception as e:
    status_label.config(text=f"Connection Error", fg="red")
    print(f"Could not connect to MQTT Broker: {e}")

client.loop_start()
root.mainloop()
client.loop_stop()