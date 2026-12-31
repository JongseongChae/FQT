from agents.fql import FQLAgent
from agents.hql_fql import HQLFQLAgent
from agents.nstep_fql import NStepFQLAgent
from agents.pql_fql import PQLFQLAgent
from agents.qcfql import QCFQLAgent
from agents.qtfql import QTFQLAgent

agents = dict(
    fql=FQLAgent,
    nstep_fql=NStepFQLAgent,
    qcfql=QCFQLAgent,
    qtfql=QTFQLAgent,
    hql_fql=HQLFQLAgent,
    pql_fql=PQLFQLAgent,
)
