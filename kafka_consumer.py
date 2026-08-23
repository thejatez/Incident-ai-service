import json
import logging
from kafka import KafkaConsumer
from threading import Thread
import time

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

class IncidentConsumer:
    def __init__(self, bootstrap_servers='localhost:9092'):
        self.bootstrap_servers = bootstrap_servers
        self.consumer = None
        self.running = False
        self.thread = None

    def start(self):
        self.running = True
        self.thread = Thread(target=self._consume, daemon=True)
        self.thread.start()
        logger.info("Incident Kafka Consumer started")

    def stop(self):
        self.running = False
        if self.consumer:
            self.consumer.close()
        logger.info("Incident Kafka Consumer stopped")

    def _consume(self):
        try:
            self.consumer = KafkaConsumer(
                'incident-created-topic',
                bootstrap_servers=[self.bootstrap_servers],
                group_id='python-triage-group',
                auto_offset_reset='earliest',
                value_deserializer=lambda m: json.loads(m.decode('utf-8')),
                consumer_timeout_ms=1000
            )

            logger.info("Connected to Kafka broker at %s", self.bootstrap_servers)
            logger.info("Subscribed to topic: incident-created-topic")

            while self.running:
                try:
                    for message in self.consumer:
                        if not self.running:
                            break
                        
                        incident_data = message.value
                        logger.info("=" * 80)
                        logger.info("KAFKA EVENT RECEIVED FROM JAVA")
                        logger.info("=" * 80)
                        logger.info(f"Event Type: incident-created")
                        logger.info(f"Incident ID: {incident_data.get('id')}")
                        logger.info(f"Title: {incident_data.get('title')}")
                        logger.info(f"Description: {incident_data.get('description', 'N/A')}")
                        logger.info(f"Created By: {incident_data.get('createdBy')}")
                        logger.info(f"Created At: {incident_data.get('createdAt')}")
                        logger.info("=" * 80)
                        
                except StopIteration:
                    pass
                except Exception as e:
                    logger.error(f"Error consuming message: {e}")
                    time.sleep(2)  # Backoff before retry

        except Exception as e:
            logger.error(f"Failed to connect to Kafka: {e}")

incident_consumer = IncidentConsumer()
