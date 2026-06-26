# Security Policy

## Supported Versions

| Version | Supported |
|:--|:--|
| 2.x.x | ✅ Active support |
| 1.x.x | ❌ End of life |

## Reporting a Vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

Please report security issues via GitHub's private vulnerability reporting:
1. Go to the **Security** tab of this repository
2. Click **Report a vulnerability**
3. Fill out the form with as much detail as possible

We will respond within **72 hours** and aim to release a patch within **7 days** for critical issues.

## Security Best Practices

### API Deployment
- Add authentication (OAuth2/JWT) before exposing the API publicly
- Use HTTPS in production (reverse proxy with nginx + Let's Encrypt)
- Rate limit endpoints (we ship with slowapi support)
- Validate all inputs (Pydantic v2 validation is included)

### Data
- Never commit real passenger data or PII to the repository
- Use environment variables for secrets (`.env` file, never committed)
- The synthetic generator creates fully anonymous data

### Dependencies
- We use GitHub Dependabot for automated dependency updates
- Pin all major dependencies in `requirements.txt`
- Run `pip audit` regularly to check for known vulnerabilities

## Out of Scope

- Denial of service attacks on demo deployments
- Issues requiring physical access to servers
- Issues in dependencies (report directly to the dependency maintainer)
