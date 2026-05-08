"""
OpenTelemetry latency tracer.

Instruments the key timestamps in the live navigation loop:
  slam_pose_received → waypoint_computed → command_sent → (rover executes)

Use the traces to measure effective Agora round-trip and tune the MPPI horizon.
"""
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter


_tracer: trace.Tracer | None = None


def init(otlp_endpoint: str = "http://localhost:4317") -> None:
    global _tracer
    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint)))
    trace.set_tracer_provider(provider)
    _tracer = trace.get_tracer("earthrover.navigation")


def get() -> trace.Tracer:
    if _tracer is None:
        init()
    return _tracer
