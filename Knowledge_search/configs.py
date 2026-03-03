"""
Configuration - sets environment variables for database connections.
Replace the placeholder values with real server details to enable live search.
"""
import os

os.environ.setdefault("neo4j_ip", "localhost")
os.environ.setdefault("neo4j_pass", "password")
os.environ.setdefault("elasticsearch_node_dns", "localhost")
os.environ.setdefault("master_node_dns", "localhost")
