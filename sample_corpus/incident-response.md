# Incident Response

## Declaring an incident

Anyone at Lantern Field Systems may declare an incident when a customer-facing service is unavailable, returning incorrect results, or losing data. The person who declares the incident opens a channel named with the date and a short slug, then pages the on-call engineer for the affected service. Declaring early is never penalised, even if the problem turns out to be minor.

## Severity levels

Severity one means customers cannot complete a core task or data is being lost. Severity two means a core task works but is degraded, slow, or available only to some customers. Severity three covers internal tools and cosmetic faults. Severity one incidents require a status update every thirty minutes until the service recovers.

## Roles during an incident

The incident commander coordinates the response and owns external communication. The operations lead runs the technical investigation. A scribe records decisions, timestamps, and commands that were executed. One person may hold two roles in a small incident, but the commander should not also be the person typing production commands.

## After the incident

A blameless review is scheduled within five working days of any severity one or severity two incident. The review produces a timeline, the contributing causes, and follow-up actions with named owners and due dates. Follow-up actions older than sixty days are escalated to the engineering director.
