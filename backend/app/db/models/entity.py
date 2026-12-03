"""Entity models: machines, components, sensors, inspections."""

from datetime import datetime
from sqlalchemy import Column, String, Text, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from app.db.base import Base
from app.db.guid_type import GUID, new_uuid


class Machine(Base):
    __tablename__ = "machines"

    id = Column(GUID, primary_key=True, default=new_uuid)
    machine_id = Column(String(255), nullable=False, index=True)
    name = Column(String(255), nullable=True)
    description = Column(Text, nullable=True)
    source_dataset_id = Column(GUID, ForeignKey("datasets.id"), nullable=True)
    source_file = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    components = relationship("Component", back_populates="machine")
    inspections = relationship("Inspection", back_populates="machine")


class Component(Base):
    __tablename__ = "components"

    id = Column(GUID, primary_key=True, default=new_uuid)
    component_id = Column(String(255), nullable=False, index=True)
    machine_id = Column(GUID, ForeignKey("machines.id"), nullable=True)
    name = Column(String(255), nullable=True)
    description = Column(Text, nullable=True)
    source_dataset_id = Column(GUID, ForeignKey("datasets.id"), nullable=True)
    source_file = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    machine = relationship("Machine", back_populates="components")
    sensors = relationship("Sensor", back_populates="component")


class Sensor(Base):
    __tablename__ = "sensors"

    id = Column(GUID, primary_key=True, default=new_uuid)
    sensor_id = Column(String(255), nullable=False, index=True)
    component_id = Column(GUID, ForeignKey("components.id"), nullable=True)
    sensor_type = Column(String(100), nullable=True)
    unit = Column(String(50), nullable=True)
    source_dataset_id = Column(GUID, ForeignKey("datasets.id"), nullable=True)
    source_file = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    component = relationship("Component", back_populates="sensors")


class Inspection(Base):
    __tablename__ = "inspections"

    id = Column(GUID, primary_key=True, default=new_uuid)
    inspection_id = Column(String(255), nullable=False, index=True)
    machine_id = Column(GUID, ForeignKey("machines.id"), nullable=True)
    component_id = Column(GUID, ForeignKey("components.id"), nullable=True)
    inspection_type = Column(String(100), nullable=True)
    timestamp = Column(DateTime, nullable=True)
    source_dataset_id = Column(GUID, ForeignKey("datasets.id"), nullable=True)
    source_file = Column(String(500), nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    machine = relationship("Machine", back_populates="inspections")
