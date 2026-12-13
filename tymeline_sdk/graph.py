"""Knowledge-graph client helpers ().

Standalone mixins the coordinator wires into ``TymelineClient`` and
``AsyncTymelineClient`` (add ``GraphMixin`` / ``AsyncGraphMixin`` to the
class bases). Methods use the clients' existing ``_request`` transport,
so authentication, retries and typed errors behave exactly like the
rest of the SDK. Response dicts are returned exactly as received;
unknown fields are preserved.

Graph writes (relationship edits, proposals, decisions) are
administrative calls: they raise typed errors and never spool — a
relationship edit is not an offline-capturable memory event.

Surfacing (confirmed behaviour): inferred edges below 0.75 confidence are not
returned by default. ``include_below_threshold=True`` is a test/admin
escape hatch; production agents should leave it off. No inferred edge
is ever auto-promoted: ``propose_graph_edge`` only creates a pending
approval, and ``decide_graph_approval`` requires a human principal with
the promote scope (Phase 1 Q4).
"""
from __future__ import annotations

from urllib.parse import quote


def _bool_param(value):
    return "true" if value else "false"


def _neighbours_params(depth, edge_types, project_id, include_inferred,
                       include_below_threshold, max_nodes):
    params = {"depth": depth,
              "include_inferred": _bool_param(include_inferred),
              "include_below_threshold": _bool_param(include_below_threshold)}
    if edge_types:
        params["edge_types"] = ",".join(str(t) for t in edge_types)
    if project_id is not None:
        params["project_id"] = project_id
    if max_nodes is not None:
        params["max_nodes"] = max_nodes
    return params


def _path_params(from_id, to_id, max_depth, edge_types, include_inferred,
                 include_below_threshold):
    params = {"from": from_id, "to": to_id, "max_depth": max_depth,
              "include_inferred": _bool_param(include_inferred),
              "include_below_threshold": _bool_param(include_below_threshold)}
    if edge_types:
        params["edge_types"] = ",".join(str(t) for t in edge_types)
    return params


def _subgraph_params(project_id, types, since, until, limit, aggregate,
                     include_inferred):
    params = {"limit": limit, "aggregate": _bool_param(aggregate),
              "include_inferred": _bool_param(include_inferred)}
    if project_id is not None:
        params["project_id"] = project_id
    if types:
        params["types"] = ",".join(str(t) for t in types)
    if since is not None:
        params["since"] = since
    if until is not None:
        params["until"] = until
    return params


class GraphMixin:
    """Graph methods for the synchronous client (uses ``self._request``)."""

    def graph_neighbours(self, node_id, *, depth=1, edge_types=None,
                         project_id=None, include_inferred=True,
                         include_below_threshold=False, max_nodes=None):
        """Bounded neighbourhood of a node (TYM- id or ``ref:<slug>``).

        Returns ``{root, nodes, edges, truncated, ...}``; every edge
        carries provenance (``source_path``, ``source_line``,
        ``source_field``) and a BFS ``direction``. Requires read scope.
        """
        return self._request(
            "GET", f"/v1/graph/neighbours/{quote(str(node_id), safe='')}",
            params=_neighbours_params(depth, edge_types, project_id,
                                      include_inferred,
                                      include_below_threshold, max_nodes))

    def graph_path(self, from_id, to_id, *, max_depth=6, edge_types=None,
                   include_inferred=True, include_below_threshold=False):
        """Shortest graph path between two nodes, or ``{found: false}``."""
        return self._request(
            "GET", "/v1/graph/path",
            params=_path_params(from_id, to_id, max_depth, edge_types,
                                include_inferred, include_below_threshold))

    def graph_subgraph(self, *, project_id=None, types=None, since=None,
                       until=None, limit=500, aggregate=False,
                       include_inferred=True):
        """Bounded subgraph: ``form: "full"`` under the node cap,
        ``form: "supernodes"`` (community aggregates) above it."""
        return self._request(
            "GET", "/v1/graph/subgraph",
            params=_subgraph_params(project_id, types, since, until, limit,
                                    aggregate, include_inferred))

    def graph_communities(self, *, project_id=None, resolution=1.0):
        """Community assignments plus derived summaries (``derived: true``)."""
        params = {"resolution": resolution}
        if project_id is not None:
            params["project_id"] = project_id
        return self._request("GET", "/v1/graph/communities", params=params)

    def graph_importance(self, *, project_id=None, limit=50):
        """PageRank-ranked nodes with scores and provenance paths."""
        params = {"limit": limit}
        if project_id is not None:
            params["project_id"] = project_id
        return self._request("GET", "/v1/graph/importance", params=params)

    def edit_relationship(self, source_id, verb, target_id, action="add"):
        """Add/remove a frontmatter relationship (write scope).

        Writes Markdown through the server write path; Decision/Task
        sources also produce a Timeline entry. Returns the edit receipt
        including the projected explicit edge on add.
        """
        return self._request("POST", "/v1/graph/edges", json_body={
            "source_id": source_id, "verb": verb, "target_id": target_id,
            "action": action})

    def propose_graph_edge(self, edge_id, reason=""):
        """Propose promoting a surfaced inferred edge (promote-propose
        scope). Creates a pending approval; Markdown is unchanged until
        a human approves."""
        return self._request(
            "POST",
            f"/v1/graph/edges/inferred/{quote(str(edge_id), safe='')}/propose",
            json_body={"reason": reason})

    def list_graph_approvals(self, status=None):
        """List graph-edge promotion approvals (``{"approvals": [...]}``)."""
        params = {"status": status} if status is not None else None
        return self._request("GET", "/v1/graph/approvals", params=params)

    def decide_graph_approval(self, approval_id, approve=True, reason=""):
        """Approve/reject a graph-edge proposal (human + promote scope).

        Approval writes the relationship into the source record's
        frontmatter with audit and a Timeline entry.
        """
        verb = "approve" if approve else "reject"
        return self._request(
            "POST",
            f"/v1/graph/approvals/{quote(str(approval_id), safe='')}/{verb}",
            json_body={"reason": reason})

    def approve_graph_edge(self, approval_id, reason=""):
        """Approve a graph-edge proposal (human + promote scope)."""
        return self.decide_graph_approval(approval_id, approve=True,
                                          reason=reason)

    def reject_graph_edge(self, approval_id, reason=""):
        """Reject a graph-edge proposal (human + promote scope)."""
        return self.decide_graph_approval(approval_id, approve=False,
                                          reason=reason)


class AsyncGraphMixin:
    """Graph methods for the async client (uses ``await self._request``)."""

    async def graph_neighbours(self, node_id, *, depth=1, edge_types=None,
                               project_id=None, include_inferred=True,
                               include_below_threshold=False, max_nodes=None):
        """Bounded neighbourhood of a node (TYM- id or ``ref:<slug>``)."""
        return await self._request(
            "GET", f"/v1/graph/neighbours/{quote(str(node_id), safe='')}",
            params=_neighbours_params(depth, edge_types, project_id,
                                      include_inferred,
                                      include_below_threshold, max_nodes))

    async def graph_path(self, from_id, to_id, *, max_depth=6, edge_types=None,
                         include_inferred=True, include_below_threshold=False):
        """Shortest graph path between two nodes, or ``{found: false}``."""
        return await self._request(
            "GET", "/v1/graph/path",
            params=_path_params(from_id, to_id, max_depth, edge_types,
                                include_inferred, include_below_threshold))

    async def graph_subgraph(self, *, project_id=None, types=None, since=None,
                             until=None, limit=500, aggregate=False,
                             include_inferred=True):
        """Bounded subgraph (full or supernode form)."""
        return await self._request(
            "GET", "/v1/graph/subgraph",
            params=_subgraph_params(project_id, types, since, until, limit,
                                    aggregate, include_inferred))

    async def graph_communities(self, *, project_id=None, resolution=1.0):
        """Community assignments plus derived summaries."""
        params = {"resolution": resolution}
        if project_id is not None:
            params["project_id"] = project_id
        return await self._request("GET", "/v1/graph/communities", params=params)

    async def graph_importance(self, *, project_id=None, limit=50):
        """PageRank-ranked nodes with scores and provenance paths."""
        params = {"limit": limit}
        if project_id is not None:
            params["project_id"] = project_id
        return await self._request("GET", "/v1/graph/importance", params=params)

    async def edit_relationship(self, source_id, verb, target_id, action="add"):
        """Add/remove a frontmatter relationship (write scope)."""
        return await self._request("POST", "/v1/graph/edges", json_body={
            "source_id": source_id, "verb": verb, "target_id": target_id,
            "action": action})

    async def propose_graph_edge(self, edge_id, reason=""):
        """Propose promoting a surfaced inferred edge (promote-propose)."""
        return await self._request(
            "POST",
            f"/v1/graph/edges/inferred/{quote(str(edge_id), safe='')}/propose",
            json_body={"reason": reason})

    async def list_graph_approvals(self, status=None):
        """List graph-edge promotion approvals."""
        params = {"status": status} if status is not None else None
        return await self._request("GET", "/v1/graph/approvals", params=params)

    async def decide_graph_approval(self, approval_id, approve=True, reason=""):
        """Approve/reject a graph-edge proposal (human + promote scope)."""
        verb = "approve" if approve else "reject"
        return await self._request(
            "POST",
            f"/v1/graph/approvals/{quote(str(approval_id), safe='')}/{verb}",
            json_body={"reason": reason})

    async def approve_graph_edge(self, approval_id, reason=""):
        """Approve a graph-edge proposal (human + promote scope)."""
        return await self.decide_graph_approval(approval_id, approve=True,
                                                reason=reason)

    async def reject_graph_edge(self, approval_id, reason=""):
        """Reject a graph-edge proposal (human + promote scope)."""
        return await self.decide_graph_approval(approval_id, approve=False,
                                                reason=reason)
