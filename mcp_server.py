# ==============================================================================
# File: mcp_server.py
# What this file does in plain English:
# This tiny file turns our hospital triage lookup into a plug-and-play MCP
# (Model Context Protocol) tool! Any AI client (like Claude Desktop or an IDE)
# can connect here and ask for a patient's risk status using a universal standard.
# ==============================================================================

from mcp.server.fastmcp import FastMCP
from tools import check_patient_triage_status

# Create the FastMCP server instance with a clear service name
mcp = FastMCP('PulseAI-Healthcare-Tools')


# Function: check_patient_triage
# What it does: Exposes our patient lookup function as an official MCP tool
# that accepts a patient ID string and returns structured vitals + ICU risk info.
@mcp.tool()
def check_patient_triage(record_id: str) -> dict:
    """Look up clinical triage vitals and ICU escalation status for a patient ID."""
    return check_patient_triage_status(record_id)


if __name__ == '__main__':
    mcp.run()
