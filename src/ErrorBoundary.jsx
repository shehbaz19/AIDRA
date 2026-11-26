import React from 'react';

export default class ErrorBoundary extends React.Component {
  constructor(props) {
    super(props);
    this.state = { hasError: false, error: null };
  }

  static getDerivedStateFromError(error) {
    return { hasError: true, error };
  }

  componentDidCatch(error, info) {
    console.error('App error:', error, info);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div style={{ minHeight: '100vh', background: '#080c14', color: '#c2d4f0', display: 'flex', alignItems: 'center', justifyContent: 'center', padding: 24, fontFamily: "'DM Mono', monospace" }}>
          <div style={{ maxWidth: 560, border: '1px solid #1a2a3a', background: '#0e1117', borderRadius: 12, padding: 20 }}>
            <div style={{ color: '#E24B4A', fontSize: 18, marginBottom: 8 }}>Something went wrong</div>
            <div style={{ color: '#5a7090', fontSize: 12, lineHeight: 1.6 }}>
              The interface hit a render error. The app was kept visible instead of showing a blank screen.
            </div>
            {this.state.error && (
              <pre style={{ marginTop: 12, whiteSpace: 'pre-wrap', color: '#EF9F27', fontSize: 11, overflowX: 'auto' }}>
                {String(this.state.error)}
              </pre>
            )}
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
