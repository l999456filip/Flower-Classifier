# Simplified MQTT Subscriber with a Tkinter GUI
# Receives a simple string (e.g., "hello") and displays it.

import tkinter as tk
import paho.mqtt.client as mqtt

# --- MQTT Configuration ---
# IMPORTANT: Change this to your broker's IP address.
MQTT_BROKER = "10.157.189.190"
MQTT_PORT = 1883
MQTT_TOPIC = "phone/text" # Must match the topic on your ESP32

# --- MQTT Callback Functions ---

def on_connect(client, userdata, flags, rc):
    """Callback for when the client connects to the broker."""
    if rc == 0:
        print("Connected to MQTT Broker!")
        client.subscribe(MQTT_TOPIC)
        status_label.config(text=f"Connected to {MQTT_BROKER}", fg="green")
    else:
        print(f"Failed to connect, return code {rc}\n")
        status_label.config(text=f"Failed to connect", fg="red")

def on_message(client, userdata, msg):
    """Callback for when a message is received."""
    payload = msg.payload.decode()
    print(f"Received: {payload}")
    
    # Update the main message label safely from the MQTT thread
    root.after(0, lambda: message_label.config(text=payload))


# --- GUI Setup ---
root = tk.Tk()
root.title("MQTT Message Viewer")
root.geometry("400x200")

main_frame = tk.Frame(root, padx=20, pady=20)
main_frame.pack(expand=True, fill="both")

status_label = tk.Label(main_frame, text="Connecting...", font=("Helvetica", 10), fg="orange")
status_label.pack(pady=(0, 10))


# A single label to display the incoming message
message_label = tk.Label(main_frame, text="< Waiting for message >", font=("Helvetica", 20))
message_label.pack(pady=10, expand=True)

# Entry and button to publish a message
publish_entry = tk.Entry(main_frame, font=("Helvetica", 14))
publish_entry.pack(pady=(10, 0), fill="x")

def publish_message():
    msg = publish_entry.get()
    if msg:
        client.publish(MQTT_TOPIC, msg)
        status_label.config(text=f"Published: {msg}", fg="blue")
        # Also send to phone as a prediction
        try:
            send_prediction_to_phone(msg)
        except Exception as e:
            print(f"Error sending prediction to phone: {e}")

publish_button = tk.Button(main_frame, text="Send to Phone", command=publish_message, font=("Helvetica", 12))
publish_button.pack(pady=(5, 0))


# --- MQTT Client Setup & Start ---
client = mqtt.Client()
client.on_connect = on_connect
client.on_message = on_message

try:
    client.connect(MQTT_BROKER, MQTT_PORT, 60)
except Exception as e:
    status_label.config(text=f"Connection Error", fg="red")
    print(f"Could not connect to MQTT Broker: {e}")

# Start the network loop in a background thread
client.loop_start()

# Start the GUI main loop (this is a blocking call)
root.mainloop()

# Stop the network loop when the GUI is closed
client.loop_stop()

def send_prediction_to_phone(prediction):
    """Send the model's prediction to the phone via MQTT."""
    try:
        # Publish prediction to the main topic
        client.publish(MQTT_TOPIC, str(prediction))
        print(f"Sent prediction to phone: {prediction}")
        status_label.config(text=f"Prediction sent: {prediction}", fg="blue")
        # --- Publish count to a separate topic ---
        if not hasattr(send_prediction_to_phone, 'count'):
            send_prediction_to_phone.count = 0
        send_prediction_to_phone.count += 1
        count_topic = "flower/prediction_count"
        client.publish(count_topic, str(send_prediction_to_phone.count))
        print(f"Sent count to phone: {send_prediction_to_phone.count}")
    except Exception as e:
        print(f"Error sending prediction: {e}")
        status_label.config(text=f"Error sending prediction", fg="red")

def send_model_prediction(prediction):
    """Call this function from your model code to send a prediction to your phone via MQTT GUI."""
    send_prediction_to_phone(prediction)

def show_and_send_prediction(prediction):
    """Display the prediction in the GUI and send it to the phone automatically."""
    # Update the GUI label
    message_label.config(text=str(prediction))
    # Send to phone
    send_prediction_to_phone(prediction)
    print(f"Prediction shown and sent: {prediction}")

def send_model_result(result):
    """Call this from your model code to automatically show and send the prediction result."""
    show_and_send_prediction(result)

# Example usage from your model code:
# from notebooks.mqtt_gui_demo import send_model_result
# send_model_result(prediction)

# Example: send a model prediction to your phone
if __name__ == "__main__":
    # Replace this with your actual model prediction
    example_prediction = "sunflower"
    send_prediction_to_phone(example_prediction)